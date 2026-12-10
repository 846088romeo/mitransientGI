# Arquitectura y flujo de datos

## Flujo implementado en la demo

```mermaid
flowchart LR
    pump["PumpLaser<br/>configuración"] --> source
    crystal["BBOCrystal<br/>configuración"] --> source
    source["SPDCPairSource.sample_pair(...)"] --> pair
    pair["PhotonPair<br/>signal: OpticalPath<br/>idler: OpticalPath"]
    pair --> sp["SP450 en la demo<br/>transmisión escalar aplicada<br/>al peso de cada path"]
    sp --> lp["LP650.apply(path)<br/>FilterResult"]
    lp --> lens_in["L0<br/>omitida con --no-lenses"]
    lens_in --> dm["DShapedMirror.interact(path)<br/>DMirrorResult"]

    dm -->|"signal: reflected_path"| mirror["M.interact(path)<br/>MirrorResult"]
    mirror --> s_lenses["L1 → L2<br/>omitidas con --no-lenses"]
    s_lenses --> s_bp["BP signal<br/>FilterResult.path"]
    s_bp --> signal_detector["CASPER idealizado<br/>PlanarDetector.detect(path)"]

    dm -->|"idler: transmitted_path"| i_lenses["L3 → L4<br/>omitidas con --no-lenses"]
    i_lenses --> target["Target.interact(path)<br/>TargetResult"]
    target --> collect["L5 → BP → L6<br/>L5/L6 omitidas con --no-lenses"]
    collect --> bucket_detector["Bucket idealizado<br/>PlanarDetector.detect(path)"]

    signal_detector --> coincidence["coincidence_histogram(...)"]
    bucket_detector --> coincidence
    coincidence --> histogram["mi.Float<br/>histograma de coincidencias"]

    qwp["QWP.interact(path)<br/>QWPResult"] -. "API implementada;<br/>aún no conectada en la demo" .-> l0
```

La SP450 está físicamente antes del BBO. La demo no traza el pump por ese
filtro: evalúa su transmisión en la longitud de onda del pump y la usa como
factor de peso de los paths generados. Del mismo modo, `PumpLaser` es una
configuración de la fuente, no un `OpticalPath` que recorra el montaje.
La opción `--no-lenses` omite L0–L6; los filtros, espejos, máscara y detectores
siguen activos.

## Contrato de datos principal

`OpticalPath` es el estado que comparten los componentes que propagan un rayo:

| Campo | Contenido |
|---|---|
| `ray` | Origen y dirección del rayo (`mi.Ray3f`). |
| `weight` | Contribución o throughput esperado del rayo (`mi.Float`). |
| `opl` | Longitud de camino óptico acumulada, en metros. |
| `emission_time_s` | Instante de emisión del par, en segundos. |
| `wavelength_nm` | Longitud de onda del fotón, en nanómetros. |
| `stokes` | Estado de polarización `[I, Q, U, V]` (`mi.Vector4f`). |
| `polarization_reference` | Eje transversal que define la referencia +Q (`mi.Vector3f`). |

Cada componente devuelve un resultado que contiene el path actualizado y, si
procede, magnitudes de la interacción:

| Componente | Entrada | Salida relevante |
|---|---|---|
| `SPDCPairSource.sample_pair(...)` | Configuración pump/BBO y muestras | `PhotonPair(signal, idler)`, ambos `OpticalPath`. |
| Filtro espectral | `OpticalPath` | `FilterResult(path, transmission)`. |
| QWP | `OpticalPath` | `QWPResult(path, distance, aperture_weight)`. |
| Lente delgada | `OpticalPath` | `ThinLensResult(path, distance, aperture_weight)`. |
| D-shaped mirror | `OpticalPath` | `DMirrorResult(reflected_path, transmitted_path, ...)`. |
| Espejo plano | `OpticalPath` | `MirrorResult(path, distance, aperture_weight)`. |
| Máscara transmisiva | `OpticalPath` | `TargetResult(path, distance, transmission, local_position)`. |
| Detector | `OpticalPath` | `DetectorEvent`, con peso, OPL y tiempo de llegada. |
| Coincidencias | Eventos signal/bucket emparejados | Histograma `mi.Float`. |

`PlanarDetector.detect` termina el recorrido de ese brazo: devuelve un
`DetectorEvent`, no otro `OpticalPath`. El histograma empareja los eventos
signal y bucket correspondientes al mismo par generado.

## Alcance actual

La demo ejecuta una simulación forward con posiciones y aperturas ilustrativas.
La fuente SPDC y el cristal BBO son aproximados; la geometría no está calibrada
con el experimento real. El QWP ya tiene una interfaz y un modelo ideal, pero
todavía no se aplica en `run_qghost_optical_demo.py`. La demo tampoco constituye
por sí sola un optimizador diferenciable de alineación frente a medidas.
