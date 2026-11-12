"""Vectorized statistical ghost-imaging integrator."""

from __future__ import annotations

import drjit as dr
import mitsuba as mi
import numpy as np
from tqdm import tqdm

from ..films.ghost_film import GhostTransientFilm
from ..emitters.spdc import SPDCPairEmitter
from .common import TransientADIntegrator


class QGhostIntegrator(TransientADIntegrator):
    """Generate correlated rays and record unlabelled detector streams."""

    def __init__(self, props: mi.Properties):
        super().__init__(props)

        # Intrinsic SPAD parameters
        default_dist = abs(float(props.get("spad_z", 1.0)))
        self.spad_distance = float(props.get("spad_distance", default_dist))
        self.spad_half_width = mi.Float(props.get("spad_half_width", 0.3))
        self.spad_half_height = mi.Float(props.get("spad_half_height", 0.3))
        self.bucket_radius = mi.Float(props.get("bucket_radius", 3.0))

        # Emission and detection parameters
        self.event_weight = mi.Float(props.get("event_weight", 1.0))
        self.pair_rate_hz = mi.Float(props.get("pair_rate_hz", 1e10))
        self.signal_jitter_ps = mi.Float(props.get("signal_jitter_ps", 0.0))
        self.bucket_jitter_ps = mi.Float(props.get("bucket_jitter_ps", 0.0))
        self.time_quantization_ps = mi.Float(props.get("time_quantization_ps", 0.0))
        self.pde = mi.Float(props.get("pde", 1.0))

        # Participating media parameters
        self.sigma_s = mi.Float(props.get("sigma_s", 0.0)) # Scattering coefficient
        self.sigma_a = mi.Float(props.get("sigma_a", 0.0)) # Absorption coefficient
        g_clamped = float(np.clip(float(props.get("g_hg", 0.0)), -1.0, 1.0))
        self.g_hg = mi.Float(g_clamped) # Henyey-Greenstein phase function parameter

        # Configuration flags
        self.debug = mi.Bool(props.get("debug", False))
        self.auto_temporal_window = mi.Bool(props.get("auto_temporal_window", True))

        # Optical frame parameters
        self.spad_center = None
        self.spad_normal = None
        self.spad_right = None
        self.spad_up = None
        self.signal_max_opl = None

    @property
    def spad_z(self) -> mi.Float:
        """Compatibility property for the SPAD distance along the optical axis."""
        return mi.Float(-self.spad_distance)

    @staticmethod
    def _to_point3f(arr) -> mi.Point3f:
        return mi.Point3f(*[float(x) for x in np.asarray(arr).reshape(3)])

    @staticmethod
    def _to_vector3f(arr) -> mi.Vector3f:
        return mi.Vector3f(*[float(x) for x in np.asarray(arr).reshape(3)])

    def _configure_optics_from_camera(self, scene, sensor, film):
        """Aligns the SPAD plane with the camera's optical frame."""
        # Extract the camera's optical frame
        cam_to_world = sensor.world_transform()
        cam_origin = np.asarray(cam_to_world.transform_affine(mi.Point3f(0.0, 0.0, 0.0))).reshape(3)
        cam_forward = np.asarray(cam_to_world.transform_affine(mi.Point3f(0.0, 0.0, 1.0))).reshape(3) - cam_origin
        cam_up = np.asarray(cam_to_world.transform_affine(mi.Point3f(0.0, 1.0, 0.0))).reshape(3) - cam_origin

        cam_forward /= np.linalg.norm(cam_forward)
        cam_up /= np.linalg.norm(cam_up)
        cam_right = np.cross(cam_forward, cam_up)
        cam_right /= np.linalg.norm(cam_right)
        cam_up = np.cross(cam_right, cam_forward)

        sensor_params = mi.traverse(sensor)
        fov_x_deg = float(np.asarray(sensor_params["x_fov"]).item())
        aspect = float(film.size().x) / float(film.size().y)

        half_fov_x = np.radians(fov_x_deg * 0.5)
        half_fov_y = np.arctan(np.tan(half_fov_x) / aspect)

        # Keep the SPDC source position from the XML and use the camera only
        # as the direction/FOV reference.
        emitter = scene.emitters()[0]
        source = np.asarray(emitter.source, dtype=float).reshape(3)
        em_params = mi.traverse(emitter)
        em_params["target"] = self._to_point3f(source + cam_forward)
        # sample_pair samples a square in the tangent plane. The per-axis
        # limit must therefore be the larger image half-angle.
        em_params["max_angle"] = mi.Float(max(half_fov_x, half_fov_y))
        em_params.update()

        d_spad = self.spad_distance
        self.spad_center = self._to_point3f(source - d_spad * cam_forward)
        self.spad_normal = self._to_vector3f(cam_forward)
        self.spad_right = self._to_vector3f(cam_right)
        self.spad_up = self._to_vector3f(cam_up)

        self.spad_half_width = mi.Float(d_spad * np.tan(half_fov_x))
        self.spad_half_height = mi.Float(d_spad * np.tan(half_fov_y))
        self.signal_max_opl = d_spad * np.sqrt(
            1.0 + np.tan(half_fov_x) ** 2 + np.tan(half_fov_y) ** 2
        )


    def _configure_temporal_window_from_rays(self, scene, emitter, film, spp: int, margin: float = 0.1):
        """Estimates d_min and d_max by casting rays from the SPAD to the scene and measuring distances."""
        probe_rays = 4096
        sampler = mi.load_dict({"type": "independent"})
        sampler.seed(0, probe_rays)

        _, d_idler, _ = emitter.sample_pair(
                    sample=sampler.next_2d(),
                    noise_sample_idler=sampler.next_2d(),
                    noise_sample_signal=sampler.next_2d(),
                    active=mi.Bool(True),
                )
        si = scene.ray_intersect(d_idler)

        valid_mask = np.asarray(si.is_valid())
        valid_t = np.asarray(si.t)[valid_mask]
        if valid_t.size > 0:
            d_min = float(np.percentile(valid_t, 0.5))
            d_max = float(np.percentile(valid_t, 99.5))
            source = np.asarray(emitter.source, dtype=float).reshape(3)
            hit_points = np.stack(
                [
                    np.asarray(si.p.x)[valid_mask],
                    np.asarray(si.p.y)[valid_mask],
                    np.asarray(si.p.z)[valid_mask],
                ],
                axis=-1,
            )
            hit_to_bucket = np.linalg.norm(hit_points - source, axis=1)
            bucket_radius = float(np.asarray(self.bucket_radius).item())
            return_min = float(
                np.percentile(np.maximum(hit_to_bucket - bucket_radius, 0.0), 0.5)
            )
            return_max = float(
                np.percentile(hit_to_bucket + bucket_radius, 99.5)
            )
        else:
            bbox = scene.bbox()
            source = np.asarray(emitter.source, dtype=float).reshape(3)
            target = np.asarray(emitter.target, dtype=float).reshape(3)
            forward = target - source
            forward /= np.linalg.norm(forward)
            bbox_min = np.array(
                [float(bbox.min.x), float(bbox.min.y), float(bbox.min.z)]
            )
            bbox_max = np.array(
                [float(bbox.max.x), float(bbox.max.y), float(bbox.max.z)]
            )
            bbox_center = 0.5 * (bbox_min + bbox_max)
            to_bbox = bbox_center - source
            bbox_distance = np.linalg.norm(to_bbox)
            direction_cosine = float(
                np.dot(forward, to_bbox / max(bbox_distance, 1e-12))
            )
            raise RuntimeError(
                "QGhost preflight: no idler ray intersects the scene. "
                f"source={source.tolist()}, target={target.tolist()}, "
                f"scene_bbox_min={bbox_min.tolist()}, "
                f"scene_bbox_max={bbox_max.tolist()}, "
                f"bbox_center_distance={bbox_distance:.3f} m, "
                f"forward_dot_bbox={direction_cosine:.3f}. "
                "Move/rotate the scene into the camera forward hemisphere "
                "or update the camera direction; temporal bins cannot contain "
                "events when the scene receives no rays."
            )

        spad_opl = self.spad_distance

        signal_min = spad_opl
        signal_max = (
            self.signal_max_opl
            if self.signal_max_opl is not None
            else spad_opl
        )

        # Bound the bucket leg conservatively: the bucket is a disk centered
        # at the source, so its radius can shorten or lengthen the return leg.
        delta_min = d_min + return_min - signal_max
        delta_max = d_max + return_max - signal_min
        span = max(delta_max - delta_min, float(film.bin_width_opl))

        delta_min -= margin * span
        delta_max += margin * span

        film.start_opl = mi.Float(delta_min)
        film.temporal_bins = mi.UInt64(
            max(1, int(np.ceil((delta_max - delta_min) / float(film.bin_width_opl))))
        )

    def _prepare_scene(self, scene, spp: int, sensor, film):
        """Aligns SPAD with the camera and sets the teporal window."""
        emitter = scene.emitters()[0]

        self._configure_optics_from_camera(scene, sensor, film)

        if self.auto_temporal_window:
            # Automatically set the temporal window based on the scene's bounding box
            self._configure_temporal_window_from_rays(scene, emitter, film, spp)

    def render(self, scene, sensor=0, seed=0, spp=4096, develop=True,
               evaluate=True, progress_callback=None, batch_size=500000):

        if isinstance(sensor, int):
            sensor = scene.sensors()[sensor]
        film = sensor.film()
        if not isinstance(film, GhostTransientFilm):
            raise TypeError("qghost requires ghost_film")

        # Clean up the film and prepare for new rendering
        film.clear()
        film.prepare([])
        emitters = scene.emitters()
        if len(emitters) != 1 or not isinstance(emitters[0], SPDCPairEmitter):
            raise TypeError(
                "qghost requires exactly one emitter of type spdc_pair"
            )
        emitter = emitters[0]

        self._prepare_scene(scene, spp, sensor, film)

        total_pairs = spp if spp else sensor.sampler().sample_count()
        num_batches = int(np.ceil(total_pairs / batch_size))

        current_opl_offset = 0.0

        c = mi.Float(299792458.0)
        mean_delta_opl = c / self.pair_rate_hz

        sigma_t = self.sigma_s + self.sigma_a
        has_medium = sigma_t > 1e-8
        albedo = dr.select(has_medium, self.sigma_s / dr.maximum(sigma_t, 1e-10), 0.0)

        own_pbar = None
        if progress_callback is None:
            own_pbar = tqdm(total=100, desc="Rendering QGI Batches", unit="%")
            callback = lambda current, total: own_pbar.update(int((current / total) * 100) - own_pbar.n)
        else:
            callback = progress_callback
        try:

            for batch in range(num_batches):
                current_spp = min(batch_size, total_pairs - batch * batch_size)

                # Set up a sampler for the current batch
                sampler = sensor.sampler().clone()
                sampler.set_sample_count(current_spp)
                sampler.set_samples_per_wavefront(current_spp)
                sampler.seed(seed + batch, current_spp)

                # Sample correlated signal and idler rays from the SPDC emitter. The
                # signal ray is traced to the SPAD, while the idler ray is traced to
                # the scene and then reflected to the bucket detector.
                d_signal, d_idler, pair_weight = emitter.sample_pair(
                    sample=sampler.next_2d(),
                    noise_sample_idler=sampler.next_2d(),
                    noise_sample_signal=sampler.next_2d(),
                    active=mi.Bool(True)
                )

                ##############################
                ## -- SIGNAL RAY TRACING -- ##
                ##############################
                # Compute the intersection of the signal ray with the SPAD plane and
                # convert to film coordinates.
                source = emitter.source
                signal_direction = d_signal.d
                idler_direction = d_idler.d

                denom_spad = dr.dot(signal_direction, self.spad_normal)
                signal_t = dr.dot(self.spad_center - source, self.spad_normal) / dr.select(
                    dr.abs(denom_spad) < 1e-6, mi.Float(-1e-6), denom_spad)

                signal_p = source + signal_t * signal_direction
                rel_spad = signal_p - self.spad_center
                u_spad = dr.dot(rel_spad, self.spad_right)
                v_spad = dr.dot(rel_spad, self.spad_up)

                # Convert the signal intersection point to film coordinates.
                signal_x = ((-u_spad + self.spad_half_width) /
                            (2.0 * self.spad_half_width)) * mi.Float(film.size().x)
                signal_y = ((-v_spad + self.spad_half_height) /
                            (2.0 * self.spad_half_height)) * mi.Float(film.size().y)

                # Check SPAD bounds and photon detection efficiency (PDE)
                signal_active = (signal_t > 1e-6) & (dr.abs(u_spad) <= self.spad_half_width) & \
                                (dr.abs(v_spad) <= self.spad_half_height) & \
                                (sampler.next_1d() < self.pde)

                ##############################
                ## -- IDLER RAY TRACING -- ##
                ##############################

                # Trace the idler ray to the scene
                scene_si = scene.ray_intersect(d_idler)
                t_surface = dr.select(scene_si.is_valid(), scene_si.t, mi.Float(1e6))

                u_vol = dr.maximum(sampler.next_1d(), 1e-10)
                s_vol = dr.select(has_medium, -dr.log(u_vol) / dr.maximum(sigma_t, 1e-10), mi.Float(1e6))  # Sample a distance in the medium

                is_volume_event = (s_vol < t_surface) & has_medium

                # == SURFACE EVENT ==
                surface_active = scene_si.is_valid() & ~is_volume_event
                normal = scene_si.sh_frame.n
                normal = dr.select(dr.dot(normal, idler_direction) > 0.0,
                        -normal, normal)

                # Ensure the normal is pointing in the correct direction
                normal = dr.normalize(normal)
                local_sample = sampler.next_2d(surface_active)
                radius = dr.sqrt(local_sample.x)
                phi = 2.0 * dr.pi * local_sample.y
                helper = dr.select(abs(normal.y) > 0.95,
                                mi.Vector3f(1, 0, 0), mi.Vector3f(0, 1, 0))
                tangent = dr.normalize(dr.cross(helper, normal))
                bitangent = dr.cross(normal, tangent)

                # Sample a reflected ray from the scene intersection point
                reflected_surf = dr.normalize(
                    (radius * dr.cos(phi)) * tangent +
                    (radius * dr.sin(phi)) * bitangent +
                    dr.sqrt(dr.maximum(0.0, 1.0 - local_sample.x)) * normal
                )

                # Trace the reflected ray to the bucket detector and check if it falls within the bucket radius
                bucket_normal = dr.normalize(emitter.target - source)
                denom_surf = dr.dot(bucket_normal, reflected_surf)
                t_bucket_surf = dr.dot(source - scene_si.p, bucket_normal) / denom_surf
                p_bucket_surf = scene_si.p + t_bucket_surf * reflected_surf

                # Check if the bucket intersection point is within the bucket radius and if the ray is valid
                bucket_active_surf = surface_active & (denom_surf < -1e-8) & (t_bucket_surf > 1e-6) & \
                    (dr.norm(p_bucket_surf - source) <= self.bucket_radius) & (sampler.next_1d() < self.pde)

                # Calculate the relative optical path length
                rel_opl_surf = scene_si.t + t_bucket_surf

                # == VOLUME EVENT ==
                p_vol = source + s_vol * idler_direction
                u_vol_dir = sampler.next_2d(is_volume_event)
                xi1, xi2 = u_vol_dir.x, u_vol_dir.y

                abs_g = abs(self.g_hg)
                is_isotropic = abs_g < 1e-4

                sqr_term = (1.0 - self.g_hg * self.g_hg) / (1.0 - self.g_hg + 2.0 * self.g_hg * xi1)
                cos_theta_hg = (1.0 + self.g_hg * self.g_hg - sqr_term * sqr_term) / (2.0 * dr.select(is_isotropic, mi.Float(1.0), self.g_hg))
                cos_theta_iso = 1.0 - 2.0 * xi1

                cos_theta = dr.select(is_isotropic, cos_theta_iso, cos_theta_hg)
                sin_theta = dr.sqrt(dr.maximum(0.0, 1.0 - cos_theta * cos_theta))
                phi = 2.0 * dr.pi * xi2

                forward = idler_direction
                helper = dr.select(abs(forward.y) > 0.95, mi.Vector3f(1, 0, 0), mi.Vector3f(0, 1, 0))
                right = dr.normalize(dr.cross(forward, helper))
                up = dr.cross(right, forward)

                d_vol_reflected = dr.normalize(
                    sin_theta * dr.cos(phi) * right +
                    sin_theta * dr.sin(phi) * up +
                    cos_theta * forward
                )

                denom_vol = dr.dot(bucket_normal, d_vol_reflected)
                t_bucket_vol = dr.dot(source - p_vol, bucket_normal) / dr.select(abs(denom_vol) < 1e-6, mi.Float(-1e-6), denom_vol)
                p_bucket_vol = p_vol + t_bucket_vol * d_vol_reflected

                bucket_active_vol = is_volume_event & (denom_vol < -1e-8) & (t_bucket_vol > 1e-6) & \
                    (dr.norm(p_bucket_vol - source) <= self.bucket_radius) & (sampler.next_1d() < self.pde)

                rel_opl_vol = s_vol + t_bucket_vol
                safe_rel_opl_vol = dr.maximum(rel_opl_vol, 0.0)
                safe_rel_opl_surf = dr.maximum(rel_opl_surf, 0.0)

                attenuation_surface = dr.select(has_medium, dr.exp(-sigma_t * safe_rel_opl_surf), 1.0)
                attenuation_volume = albedo * dr.select(has_medium, dr.exp(-sigma_t * safe_rel_opl_vol), mi.Float(1.0))

                # Combine surface and volume events
                bucket_active = dr.select(is_volume_event, bucket_active_vol, bucket_active_surf)
                bucket_rel_opl = dr.select(is_volume_event, safe_rel_opl_vol, safe_rel_opl_surf)
                weight_attenuation = dr.select(is_volume_event, attenuation_volume, attenuation_surface)
                weight_attenuation = dr.select(dr.isfinite(weight_attenuation), weight_attenuation, mi.Float(0.0))

                # Random sampling U in (0,1]
                u = dr.maximum(sampler.next_1d(), 1e-10)

                # Conversion from pair rate to mean OPL separation, then sample an exponential
                delta_opl = -mean_delta_opl * dr.log(u)

                # Calculate the cumulative sum to obtain absolute emission times
                emission_opl = mi.Float(current_opl_offset) + dr.prefix_sum(delta_opl)

                last_emission = dr.gather(mi.Float, emission_opl, mi.UInt32(current_spp - 1))
                dr.eval(last_emission)
                current_opl_offset = float(np.asarray(last_emission).item())

                signal_rel_opl = signal_t

                # Apply jitter to the signal and bucket OPLs based on the specified jitter in picoseconds
                signal_jitter_opl = (self.signal_jitter_ps * 1e-12 * c)
                bucket_jitter_opl = (self.bucket_jitter_ps * 1e-12 * c)

                # Calculate the jittered OPLs
                u1_signal, u2_signal = sampler.next_1d(), sampler.next_1d()
                z_signal = (dr.sqrt(-2.0 * dr.log(dr.maximum(u1_signal, 1e-10)))
                            * dr.cos(2.0 * dr.pi * u2_signal))
                u1_bucket, u2_bucket = sampler.next_1d(), sampler.next_1d()
                z_bucket = (dr.sqrt(-2.0 * dr.log(dr.maximum(u1_bucket, 1e-10)))
                            * dr.cos(2.0 * dr.pi * u2_bucket))

                signal_rel_opl += signal_jitter_opl * z_signal
                bucket_rel_opl += bucket_jitter_opl * z_bucket

                # Temporal quatization
                quant_step_opl = self.time_quantization_ps * 1e-12 * c
                quant_active = quant_step_opl > 0.0
                signal_rel_opl = dr.select(quant_active,
                                    dr.round(signal_rel_opl / dr.maximum(quant_step_opl, 1e-10)) * quant_step_opl,
                                    signal_rel_opl)
                bucket_rel_opl = dr.select(quant_active,
                                    dr.round(bucket_rel_opl / dr.maximum(quant_step_opl, 1e-10)) * quant_step_opl,
                                    bucket_rel_opl)

                dr.eval(signal_x, signal_y, signal_rel_opl, bucket_rel_opl, signal_active, bucket_active, weight_attenuation)

                film.append_events(
                    pixel=mi.Point2f(signal_x, signal_y),
                    emission_opl=emission_opl,
                    signal_opl=signal_rel_opl,
                    bucket_opl=bucket_rel_opl,
                    value=self.event_weight * pair_weight * weight_attenuation,
                    signal_active=signal_active,
                    bucket_active=bucket_active,
                )

                if self.debug:
                    scene_hit_count = scene_si.is_valid()
                    film.add_debug_events(
                        mi.Point2f(signal_x, signal_y),
                        signal_active,
                        scene_hit_count,
                        bucket_active,
                    )

                    current_signal_hits = int(np.asarray(dr.sum(mi.UInt32(signal_active))).item())
                    current_scene_hits = int(np.asarray(dr.sum(mi.UInt32(scene_hit_count))).item())
                    current_bucket_hits = int(np.asarray(dr.sum(mi.UInt32(bucket_active))).item())

                    if not hasattr(film, "debug_stats") or batch == 0:
                        film.debug_stats = {
                            "pairs": 0,
                            "signal_hits": 0,
                            "scene_hits": 0,
                            "bucket_hits": 0,
                        }

                    film.debug_stats["pairs"] += current_spp
                    film.debug_stats["signal_hits"] += current_signal_hits
                    film.debug_stats["scene_hits"] += current_scene_hits
                    film.debug_stats["bucket_hits"] += current_bucket_hits
                    dr.eval(film.debug_signal_storage,
                            film.debug_scene_storage,
                            film.debug_bucket_storage)

                callback(batch + 1, num_batches)

        finally:
            if own_pbar is not None:
                own_pbar.close()

        return film.develop() if develop else None

    def traverse(self, callback):
        super().traverse(callback)
        callback.put("spad_z", self.spad_z, mi.ParamFlags.NonDifferentiable)
        callback.put("spad_half_width", self.spad_half_width,
                     mi.ParamFlags.NonDifferentiable)
        callback.put("spad_half_height", self.spad_half_height,
                     mi.ParamFlags.NonDifferentiable)
        callback.put("bucket_radius", self.bucket_radius,
                     mi.ParamFlags.NonDifferentiable)
        callback.put("pair_rate_hz", self.pair_rate_hz,
                     mi.ParamFlags.NonDifferentiable)
        callback.put("event_weight", self.event_weight,
                     mi.ParamFlags.NonDifferentiable)
        callback.put("debug", self.debug, mi.ParamFlags.NonDifferentiable)
        callback.put("signal_jitter_ps", self.signal_jitter_ps, 
                     mi.ParamFlags.NonDifferentiable)
        callback.put("bucket_jitter_ps", self.bucket_jitter_ps, 
                     mi.ParamFlags.NonDifferentiable)
        callback.put("time_quantization_ps", self.time_quantization_ps,
                     mi.ParamFlags.NonDifferentiable)
        callback.put("pde", self.pde, mi.ParamFlags.NonDifferentiable)
        callback.put("sigma_s", self.sigma_s, mi.ParamFlags.NonDifferentiable)
        callback.put("sigma_a", self.sigma_a, mi.ParamFlags.NonDifferentiable)
        callback.put("g_hg", self.g_hg, mi.ParamFlags.NonDifferentiable)

    def to_string(self):
        return "QGhostIntegrator[statistical streams, primal]"


mi.register_integrator("qghost", lambda props: QGhostIntegrator(props))
