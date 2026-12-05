"""材质：白色 ABS、印刷顶面、孔内腔、桌面与背景。"""

import bpy


def _principled(name, base_color, roughness, metallic=0.0):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    nodes = material.node_tree.nodes
    bsdf = nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*base_color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    return material, nodes, material.node_tree.links


def plastic(name="ABS-white"):
    material, nodes, links = _principled(name, (0.90, 0.90, 0.88), 0.42)
    bsdf = nodes["Principled BSDF"]
    # 轻微注塑纹理，避免完全光滑的塑料感。
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 900.0
    noise.inputs["Detail"].default_value = 2.0
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.06
    bump.inputs["Distance"].default_value = 0.00002
    links.new(noise.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return material


def printed_top(legend_path, name="ABS-legend"):
    material, nodes, links = _principled(name, (0.90, 0.90, 0.88), 0.40)
    bsdf = nodes["Principled BSDF"]
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(legend_path), check_existing=True)
    tex.interpolation = "Linear"
    uv = nodes.new("ShaderNodeUVMap")
    uv.uv_map = "UVMap"
    links.new(uv.outputs["UV"], tex.inputs["Vector"])
    links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    return material


def cavity(name="hole-cavity"):
    material, nodes, _ = _principled(name, (0.012, 0.012, 0.012), 0.85)
    return material


def molded_abs(legend_path=None, *, finish="standard"):
    """暖白 ABS 的细颗粒和粗糙度，印刷区沿用同一基材。"""
    name = "ABS-molded-print" if legend_path else "ABS-molded"
    color = (0.73, 0.745, 0.722)
    photo_finish = finish in ("photo", "photo-detail", "photo-funnel")
    material, nodes, links = _principled(name, color, 0.38)
    bsdf = nodes["Principled BSDF"]
    bsdf.inputs["Specular IOR Level"].default_value = 0.38
    coord = nodes.new("ShaderNodeTexCoord")
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 5300.0
    noise.inputs["Detail"].default_value = 2.0
    links.new(coord.outputs["Object"], noise.inputs["Vector"])
    roughness = nodes.new("ShaderNodeMapRange")
    roughness.inputs["To Min"].default_value = 0.44 if photo_finish else 0.31
    roughness.inputs["To Max"].default_value = 0.62 if photo_finish else 0.45
    links.new(noise.outputs["Fac"], roughness.inputs["Value"])
    links.new(roughness.outputs["Result"], bsdf.inputs["Roughness"])
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.19 if photo_finish else 0.14
    bump.inputs["Distance"].default_value = 0.000024
    links.new(noise.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    surface_color = None
    if photo_finish:
        mottling = nodes.new("ShaderNodeTexNoise")
        mottling.inputs["Scale"].default_value = 145.0
        mottling.inputs["Detail"].default_value = 3.0
        links.new(coord.outputs["Object"], mottling.inputs["Vector"])
        tint = nodes.new("ShaderNodeMixRGB")
        tint.inputs[1].default_value = (0.53, 0.55, 0.53, 1.0)
        tint.inputs[2].default_value = (0.68, 0.69, 0.65, 1.0)
        links.new(mottling.outputs["Fac"], tint.inputs[0])
        surface_color = tint.outputs["Color"]

    if finish in ("photo-detail", "photo-funnel"):
        # 细颗粒注塑纹路之上加入不规则的厘米级光泽变化，色差轻于反射变化。
        sheen_patches = nodes.new("ShaderNodeTexNoise")
        sheen_patches.inputs["Scale"].default_value = 55.0
        sheen_patches.inputs["Detail"].default_value = 3.2
        links.new(coord.outputs["Object"], sheen_patches.inputs["Vector"])
        reflectance = nodes.new("ShaderNodeMapRange")
        reflectance.inputs["To Min"].default_value = 0.78
        reflectance.inputs["To Max"].default_value = 1.0
        links.new(sheen_patches.outputs["Fac"], reflectance.inputs["Value"])
        pigment = nodes.new("ShaderNodeMixRGB")
        pigment.blend_type = "MULTIPLY"
        pigment.inputs[0].default_value = 0.72
        links.new(surface_color, pigment.inputs[1])
        links.new(reflectance.outputs["Result"], pigment.inputs[2])
        surface_color = pigment.outputs["Color"]

        patch_roughness = nodes.new("ShaderNodeMapRange")
        patch_roughness.inputs["To Min"].default_value = 0.27
        patch_roughness.inputs["To Max"].default_value = 0.70
        links.new(sheen_patches.outputs["Fac"], patch_roughness.inputs["Value"])
        blend_roughness = nodes.new("ShaderNodeMixRGB")
        blend_roughness.inputs[0].default_value = 0.70
        links.new(roughness.outputs["Result"], blend_roughness.inputs[1])
        links.new(patch_roughness.outputs["Result"], blend_roughness.inputs[2])
        links.new(blend_roughness.outputs["Color"], bsdf.inputs["Roughness"])

    if surface_color is not None:
        links.new(surface_color, bsdf.inputs["Base Color"])

    if legend_path:
        tex = nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(str(legend_path), check_existing=True)
        uv = nodes.new("ShaderNodeUVMap")
        uv.uv_map = "UVMap"
        links.new(uv.outputs["UV"], tex.inputs["Vector"])
        ink = nodes.new("ShaderNodeMixRGB")
        ink.blend_type = "MULTIPLY"
        ink.inputs[0].default_value = 0.76 if photo_finish else 1.0
        ink.inputs[1].default_value = (*color, 1.0)
        if surface_color is not None:
            links.new(surface_color, ink.inputs[1])
        links.new(tex.outputs["Color"], ink.inputs[2])
        links.new(ink.outputs["Color"], bsdf.inputs["Base Color"])
    return material


def socket_contact_metal():
    """镀层夹片的粗糙度变化保留局部高光，亮度由灯光与夹片朝向产生。"""
    material, nodes, links = _principled("socket contact plated metal", (0.62, 0.61, 0.57), 0.27, 0.82)
    coordinates = nodes.new("ShaderNodeTexCoord")
    grain = nodes.new("ShaderNodeTexNoise")
    grain.inputs["Scale"].default_value = 7800.0
    grain.inputs["Detail"].default_value = 1.5
    links.new(coordinates.outputs["Object"], grain.inputs["Vector"])
    roughness = nodes.new("ShaderNodeMapRange")
    roughness.inputs["To Min"].default_value = 0.18
    roughness.inputs["To Max"].default_value = 0.37
    links.new(grain.outputs["Fac"], roughness.inputs["Value"])
    links.new(roughness.outputs["Result"], nodes["Principled BSDF"].inputs["Roughness"])
    return material


def table(kind="wood"):
    if kind == "wood":
        material, nodes, links = _principled("table-wood", (0.30, 0.17, 0.08), 0.58)
        bsdf = nodes["Principled BSDF"]
        coord = nodes.new("ShaderNodeTexCoord")
        mapping = nodes.new("ShaderNodeMapping")
        mapping.inputs["Scale"].default_value = (1.0, 14.0, 1.0)
        noise = nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 22.0
        noise.inputs["Detail"].default_value = 6.0
        noise.inputs["Distortion"].default_value = 0.9
        ramp = nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].position = 0.32
        ramp.color_ramp.elements[0].color = (0.15, 0.07, 0.025, 1.0)
        ramp.color_ramp.elements[1].position = 0.66
        ramp.color_ramp.elements[1].color = (0.55, 0.34, 0.16, 1.0)
        links.new(coord.outputs["Object"], mapping.inputs["Vector"])
        links.new(mapping.outputs["Vector"], noise.inputs["Vector"])
        links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
        links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
        return material

    tones = {
        "grey": ((0.34, 0.34, 0.35), 0.75),
        # 白台面与板面同为近白色，渲染后只差约 2 个灰阶，无法分割；
        # 改为中灰，保持“浅色台面”的视觉差异，同时留出足够对比度。
        "white": ((0.30, 0.30, 0.31), 0.72),
        "dark": ((0.045, 0.045, 0.05), 0.85),
    }
    color, roughness = tones.get(kind, tones["grey"])
    material, _, _ = _principled(f"table-{kind}", color, roughness)
    return material
