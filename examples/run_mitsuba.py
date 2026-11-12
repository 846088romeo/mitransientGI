import mitsuba as mi

mi.set_variant('llvm_ad_rgb')
scene = mi.load_file('scenes/cbox_T_media.xml')
image = mi.render(scene, spp=128)
mi.util.write_bitmap('output_volpath.png', image)