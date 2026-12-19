# Builds WiFi_Intrusion_Sim.blend headless:
#   blender -b --factory-startup --python build_scene.py -- <runtime.py> <out.blend>
import bpy
import bmesh
import math
import sys
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
RUNTIME_PY, OUT = argv[0], argv[1]

# ---------------------------------------------------------------- reset
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.name = "WiFi Intrusion Sim"
for eng in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
    try:
        sc.render.engine = eng
        break
    except TypeError:
        pass
ee = sc.eevee
for attr, val in (("taa_render_samples", 32), ("taa_samples", 8), ("use_shadows", True),
                  ("use_raytracing", False), ("shadow_ray_count", 1), ("shadow_step_count", 4)):
    try:
        setattr(ee, attr, val)
    except Exception:
        pass
sc.view_settings.view_transform = "Standard"
sc.view_settings.look = "None"
sc.render.resolution_x, sc.render.resolution_y = 1920, 1080
sc.unit_settings.system = "METRIC"

world = bpy.data.worlds.new("Sky")
sc.world = world
world.use_nodes = True
bg = world.node_tree.nodes["Background"]
bg.inputs[0].default_value = (0.012, 0.016, 0.026, 1)
bg.inputs[1].default_value = 1.0

COLL = {}


def coll(name):
    if name not in COLL:
        c = bpy.data.collections.new(name)
        sc.collection.children.link(c)
        COLL[name] = c
    return COLL[name]


def hexc(h, a=1.0):
    h = h.lstrip("#")
    srgb = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in srgb]
    return (lin[0], lin[1], lin[2], a)


MATS = {}


def mat(name, color, rough=0.6, metal=0.0, emit=0.0, spec=0.4):
    if name in MATS:
        return MATS[name]
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = color
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    try:
        b.inputs["Specular IOR Level"].default_value = spec
    except Exception:
        pass
    if emit > 0:
        b.inputs["Emission Color"].default_value = color
        b.inputs["Emission Strength"].default_value = emit
    m.diffuse_color = color
    MATS[name] = m
    return m


def alpha_mat(name, color, emit=1.0, fresnel=False, mode="emit"):
    """Transparent material driven by the object's color (RGB + alpha)."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    info = nt.nodes.new("ShaderNodeObjectInfo")
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    if mode == "emit":
        sh = nt.nodes.new("ShaderNodeEmission")
        sh.inputs["Color"].default_value = color
        sh.inputs["Strength"].default_value = emit
    else:
        sh = nt.nodes.new("ShaderNodeBsdfPrincipled")
        sh.inputs["Base Color"].default_value = color
        sh.inputs["Roughness"].default_value = 0.5
        nt.links.new(info.outputs["Color"], sh.inputs["Base Color"])
    fac = info.outputs["Alpha"]
    if fresnel:
        lw = nt.nodes.new("ShaderNodeLayerWeight")
        lw.inputs["Blend"].default_value = 0.35
        mul = nt.nodes.new("ShaderNodeMath")
        mul.operation = "MULTIPLY"
        add = nt.nodes.new("ShaderNodeMath")
        add.operation = "ADD"
        nt.links.new(lw.outputs["Facing"], add.inputs[0])
        add.inputs[1].default_value = 0.02
        nt.links.new(add.outputs[0], mul.inputs[0])
        nt.links.new(info.outputs["Alpha"], mul.inputs[1])
        fac = mul.outputs[0]
    nt.links.new(fac, mix.inputs["Fac"])
    nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(sh.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    for attr, val in (("surface_render_method", "BLENDED"), ("blend_method", "BLEND")):
        try:
            setattr(m, attr, val)
        except Exception:
            pass
    try:
        m.use_transparency_overlap = True
    except Exception:
        pass
    m.diffuse_color = color
    return m


def link(o, c="House"):
    coll(c).objects.link(o)
    return o


def empty(name, loc=(0, 0, 0), parent=None, c="House"):
    o = bpy.data.objects.new(name, None)
    o.empty_display_size = 0.05
    link(o, c)
    if parent:
        o.parent = parent
    o.location = loc
    return o


def mesh_obj(name, bm, m=None, parent=None, loc=(0, 0, 0), c="House", smooth=False):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    if smooth:
        for poly in me.polygons:
            poly.use_smooth = True
    o = bpy.data.objects.new(name, me)
    link(o, c)
    if m:
        me.materials.append(m)
    if parent:
        o.parent = parent
    o.location = loc
    return o


def box(name, size, loc, m, c="House", parent=None, bevel=0.0, origin_bottom=False):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x *= size[0]
        v.co.y *= size[1]
        v.co.z *= size[2]
        if origin_bottom:
            v.co.z += size[2] / 2
    o = mesh_obj(name, bm, m, parent, loc, c)
    if bevel > 0:
        md = o.modifiers.new("bevel", "BEVEL")
        md.width = bevel
        md.segments = 2
        md.limit_method = "ANGLE"
    return o


def sphere(name, r, loc, m, c="House", parent=None, scale=(1, 1, 1), seg=24):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=seg, v_segments=seg // 2, radius=r)
    for v in bm.verts:
        v.co.x *= scale[0]
        v.co.y *= scale[1]
        v.co.z *= scale[2]
    return mesh_obj(name, bm, m, parent, loc, c, smooth=True)


def capsule(name, r, length, m, parent, loc, c, scale=(1, 1, 1)):
    """Capsule hanging down from its origin (top at 0, bottom at -length)."""
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=20, v_segments=12, radius=r)
    body = max(0.0, length - 2 * r)
    for v in bm.verts:
        if v.co.z > 1e-5:
            v.co.z += body / 2
        elif v.co.z < -1e-5:
            v.co.z -= body / 2
        v.co.x *= scale[0]
        v.co.y *= scale[1]
        v.co.z -= length / 2
    return mesh_obj(name, bm, m, parent, loc, c, smooth=True)


def cyl(name, r, h, loc, m, c="House", parent=None, seg=24, rot=(0, 0, 0)):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=seg, radius1=r, radius2=r, depth=h)
    o = mesh_obj(name, bm, m, parent, loc, c, smooth=False)
    o.rotation_euler = rot
    return o


def cone(name, r1, r2, h, loc, m, c="House", parent=None, seg=24):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=seg, radius1=r1, radius2=r2, depth=h)
    return mesh_obj(name, bm, m, parent, loc, c)


def torus(name, R, r, m, c="FX", seg=48, mseg=8):
    bm = bmesh.new()
    verts = []
    for i in range(seg):
        a = 2 * math.pi * i / seg
        ring = []
        for j in range(mseg):
            b = 2 * math.pi * j / mseg
            x = (R + r * math.cos(b)) * math.cos(a)
            y = (R + r * math.cos(b)) * math.sin(a)
            z = r * math.sin(b)
            ring.append(bm.verts.new((x, y, z)))
        verts.append(ring)
    for i in range(seg):
        for j in range(mseg):
            bm.faces.new((verts[i][j], verts[(i + 1) % seg][j], verts[(i + 1) % seg][(j + 1) % mseg],
                          verts[i][(j + 1) % mseg]))
    return mesh_obj(name, bm, m, None, (0, 0, 0), c, smooth=True)


def poly_obj(name, verts2d, z, m, c="FX", thickness=0.0):
    bm = bmesh.new()
    vs = [bm.verts.new((x, y, z)) for x, y in verts2d]
    bm.faces.new(vs)
    if thickness:
        ret = bmesh.ops.extrude_face_region(bm, geom=bm.faces[:])
        for v in [e for e in ret["geom"] if isinstance(e, bmesh.types.BMVert)]:
            v.co.z += thickness
    return mesh_obj(name, bm, m, None, (0, 0, 0), c)


# ---------------------------------------------------------------- materials
M_WALL = alpha_mat("Wall (fades)", hexc("#F2F4F7"), mode="pbr")
M_RWALL = alpha_mat("Room wall (fades)", hexc("#EEF2F7"), mode="pbr")
M_WALL_TOP = mat("Wall cut top", hexc("#3A3F47"), 0.7)
M_FLOOR_ROOM = mat("Floor room", hexc("#2E3644"), 0.45, spec=0.5)
M_FLOOR = mat("Floor tile", hexc("#252B35"), 0.6)
M_GROUND = mat("Ground", hexc("#0D1117"), 0.95, spec=0.2)
M_PATH = mat("Path", hexc("#2C333E"), 0.9)
M_ROOF = alpha_mat("Roof", hexc("#2B3647"), mode="pbr")
M_GLASS = mat("Glass", hexc("#6FA6D8"), 0.08, spec=0.9, emit=0.3)
M_FRAME = mat("Frame", hexc("#FFFFFF"), 0.5)
M_SOFA = mat("Sofa", hexc("#C9D2DE"), 0.8)
M_SOFA2 = mat("Sofa cushion", hexc("#DDE4EC"), 0.8)
M_WOOD = mat("Wood", hexc("#5B6676"), 0.5)
M_WOOD_L = mat("Wood light", hexc("#E6EAF0"), 0.5)
M_RUG = mat("Rug", hexc("#38465A"), 1.0)
M_DARK = mat("Dark", hexc("#1C2129"), 0.5)
M_WHITE = mat("White plastic", hexc("#F7F9FC"), 0.3)
M_PLANT = mat("Plant", hexc("#4E9A7A"), 0.8)
M_POT = mat("Pot", hexc("#E9EDF2"), 0.5)
M_BED = mat("Bedding", hexc("#E4E9F0"), 0.9)
M_BLUE_LED = mat("LED blue", hexc("#378ADD"), 0.3, emit=6.0)
M_PCB = mat("PCB", hexc("#1F6E3A"), 0.5)
M_PCB_BLUE = mat("PCB blue", hexc("#1E4E8C"), 0.5)
M_CHIP = mat("Chip", hexc("#B8BCC2"), 0.3, metal=0.8)
M_TEAL = mat("LD2410C accent", hexc("#1D9E75"), 0.4, emit=2.0)
M_PURPLE = mat("LD2450 accent", hexc("#7F77DD"), 0.4, emit=2.0)
M_FAN = mat("Fan grey", hexc("#A9B1BC"), 0.4)
M_FAN_D = mat("Fan dark", hexc("#4A515C"), 0.5)
M_TRUNK = mat("Trunk", hexc("#3B4350"), 0.9)
M_LEAF = mat("Leaves", hexc("#3F6F80"), 0.9)
M_ROOM_MARK = mat("Room marker", hexc("#378ADD"), 0.5, emit=1.2)
PERSON_COLS = ["#F4F6F9", "#EEF1F5", "#E8ECF1"]
M_PERSON = [mat("Person %d" % (i + 1), hexc(c), 0.32, spec=0.6) for i, c in enumerate(PERSON_COLS)]
M_PERSON_J = mat("Person joints", hexc("#AEB8C6"), 0.4)
M_CAT = mat("Cat", hexc("#BA7517"), 0.7)
M_CAT_D = mat("Cat dark", hexc("#7A4C0F"), 0.7)
M_WAVE = alpha_mat("WiFi wave", hexc("#378ADD"), emit=2.0, fresnel=True)
M_ECHO = alpha_mat("WiFi echo", hexc("#7FB8F0"), emit=3.0)
M_CONE_T = alpha_mat("Cone LD2410C", hexc("#1D9E75"), emit=1.2)
M_CONE_P = alpha_mat("Cone LD2450", hexc("#7F77DD"), emit=1.2)
M_TINT = alpha_mat("Room tint", (1, 1, 1, 1), emit=0.9)

# ---------------------------------------------------------------- ground + house
WALL_H, T = 2.6, 0.12
gp = box("Ground", (90, 90, 0.2), (0, 0, -0.105), M_GROUND, c="Base")
box("Path", (1.4, 7.0, 0.04), (-2.1, -3.6, -0.0), M_PATH, c="Exterior")
box("Porch", (2.6, 1.4, 0.12), (-2.1, -0.75, 0.0), M_PATH, c="Exterior", bevel=0.02)
box("House base", (9.9, 7.4, 0.12), (0.25, 3.5, -0.06), M_DARK, c="House")
box("Room base", (5.3, 4.3, 0.12), (2.5, 2.0, -0.061), M_DARK, c="Room")
box("Floor monitored room", (5.0 - T, 4.0 - T, 0.02), (2.5, 2.0, 0.01), M_FLOOR_ROOM, c="Room")
box("Floor living", (4.5, 4.0, 0.02), (-2.25, 2.0, 0.005), M_FLOOR, c="House")
box("Floor back", (9.5, 3.0, 0.02), (0.25, 5.5, 0.005), M_FLOOR, c="House")


def wall(name, a, b, cut=False, h=WALL_H, room=False):
    """Wall segment from a to b (axis aligned); origin at the bottom."""
    ax, ay = a
    bx, by = b
    L = math.hypot(bx - ax, by - ay)
    cx, cy = (ax + bx) / 2, (ay + by) / 2
    horiz = abs(by - ay) < 1e-6
    size = (L + T, T, h) if horiz else (T, L + T, h)
    if room:
        o = box("RWALL_" + name, size, (cx, cy, 0.0), M_RWALL, c="Room", origin_bottom=True)
        o.color = (0.93, 0.95, 0.97, 1.0)
        o.visible_shadow = False
        return o
    o = box("WALL_" + name, size, (cx, cy, 0.0), M_WALL, c="House", origin_bottom=True)
    o.color = (0.93, 0.95, 0.97, 1.0)
    o.visible_shadow = False
    return o


# front wall y=0 (cut away inside), door to living room at x -2.6..-1.6
wall("front_1", (-4.5, 0), (-2.6, 0))
wall("front_2", (-1.6, 0), (-0.06, 0))
wall("front_room", (0.0, 0), (5.0, 0), room=True)
box("WALL_front_door_top", (1.0, T, 0.5), (-2.1, 0, 2.1), M_WALL, origin_bottom=True)
# right wall x=5 (cut for the monitored room)
wall("right_room", (5.0, 0), (5.0, 4.0), room=True)
wall("right_back", (5.0, 4.06), (5.0, 7.0))
wall("back", (-4.5, 7.0), (5.0, 7.0))
wall("left", (-4.5, 0), (-4.5, 7.0))
# monitored room left wall x=0 with door y 0.5..1.3
wall("room_left_1", (0.0, 0.0), (0.0, 0.5), room=True)
wall("room_left_2", (0.0, 1.3), (0.0, 4.0), room=True)
_dt = box("RWALL_door_top", (T, 0.8, 0.5), (0.0, 0.9, 2.1), M_RWALL, c="Room", origin_bottom=True)
_dt.color = (0.93, 0.95, 0.97, 1.0)
# y=4 interior wall, door x -2.0..-1.2 (living -> kitchen)
wall("mid_1", (-4.5, 4.0), (-2.0, 4.0))
wall("mid_2", (-1.2, 4.0), (-0.06, 4.0))
wall("room_back", (0.0, 4.0), (5.0, 4.0), room=True)
box("WALL_mid_door_top", (0.8, T, 0.5), (-1.6, 4.0, 2.1), M_WALL, origin_bottom=True)
# x=0 behind (kitchen | bedroom), door y 5.0..5.8
wall("back_mid_1", (0.0, 4.06), (0.0, 5.0))
wall("back_mid_2", (0.0, 5.8), (0.0, 7.0))
box("WALL_back_door_top", (T, 0.8, 0.5), (0.0, 5.4, 2.1), M_WALL, origin_bottom=True)


def window(name, x, y, w, axis, cut=False, z0=1.0, h=1.1):
    pre = "CUTWIN_" if cut else "WIN_"
    if axis == "x":   # wall along x, window faces -y/+y
        box(pre + name + "_glass", (w, 0.02, h), (x, y, z0 + h / 2), M_GLASS)
        box(pre + name + "_frame_t", (w + 0.12, 0.16, 0.06), (x, y, z0 + h), M_FRAME)
        box(pre + name + "_frame_b", (w + 0.12, 0.2, 0.06), (x, y, z0), M_FRAME)
    else:
        box(pre + name + "_glass", (0.02, w, h), (x, y, z0 + h / 2), M_GLASS)
        box(pre + name + "_frame_t", (0.16, w + 0.12, 0.06), (x, y, z0 + h), M_FRAME)
        box(pre + name + "_frame_b", (0.2, w + 0.12, 0.06), (x, y, z0), M_FRAME)


window("front_l", -3.6, -0.07, 1.2, "x")
window("right_b", 5.07, 5.5, 1.2, "y")
window("back_1", -2.5, 7.07, 1.4, "x")
window("back_2", 2.5, 7.07, 1.4, "x")
window("left_1", -4.57, 2.0, 1.4, "y")
window("left_2", -4.57, 5.5, 1.2, "y")
box("WIN_front_door", (0.95, 0.05, 2.08), (-2.1, -0.02, 0.0), M_WOOD, origin_bottom=True)

# roof (fades away when the camera flies in)
roof = empty("ROOF", (0, 0, 0), c="House")
roof.empty_display_size = 0.01
x0, x1 = -4.85, 5.35
y0, y1, ym = -0.35, 7.35, 3.5
ez, rz = WALL_H, 4.3
bm = bmesh.new()
pts = [(x0, y0, ez - 0.05), (x1, y0, ez - 0.05), (x1, ym, rz), (x0, ym, rz),
       (x0, y1, ez - 0.05), (x1, y1, ez - 0.05)]
v = [bm.verts.new(p) for p in pts]
bm.faces.new((v[0], v[1], v[2], v[3]))
bm.faces.new((v[3], v[2], v[5], v[4]))
bm.normal_update()
r = mesh_obj("ROOF_slopes", bm, M_ROOF, roof, (0, 0, 0), "House")
sol = r.modifiers.new("thick", "SOLIDIFY")
sol.thickness = 0.12
for xx, nm in ((-4.5, "ROOF_gable_l"), (5.0, "ROOF_gable_r")):
    bm = bmesh.new()
    vv = [bm.verts.new(p) for p in ((xx, 0, ez), (xx, 7.0, ez), (xx, ym, rz - 0.12))]
    bm.faces.new(vv)
    g = mesh_obj(nm, bm, M_ROOF, roof, (0, 0, 0), "House")
    s2 = g.modifiers.new("thick", "SOLIDIFY")
    s2.thickness = 0.12
roof_r = bpy.data.objects["ROOF_slopes"]
for o in roof.children:
    o.color = (0.3, 0.35, 0.42, 1.0)
roof.color = (0.3, 0.35, 0.42, 1.0)
for o in roof.children:
    o.visible_shadow = True

# ---------------------------------------------------------------- monitored room furniture
R = "Room"
box("Rug", (2.6, 1.7, 0.012), (2.5, 1.75, 0.026), M_RUG, c=R, bevel=0.005)
# sofa against back wall
box("Sofa base", (2.0, 0.75, 0.42), (2.4, 3.55, 0.21), M_SOFA, c=R, bevel=0.04)
box("Sofa back", (2.0, 0.2, 0.45), (2.4, 3.84, 0.62), M_SOFA, c=R, bevel=0.05)
box("Sofa arm L", (0.18, 0.75, 0.25), (1.49, 3.55, 0.54), M_SOFA, c=R, bevel=0.05)
box("Sofa arm R", (0.18, 0.75, 0.25), (3.31, 3.55, 0.54), M_SOFA, c=R, bevel=0.05)
box("Cushion 1", (0.82, 0.6, 0.1), (1.98, 3.5, 0.46), M_SOFA2, c=R, bevel=0.04)
box("Cushion 2", (0.82, 0.6, 0.1), (2.82, 3.5, 0.46), M_SOFA2, c=R, bevel=0.04)
# armchair (left-back)
box("Armchair base", (0.7, 0.7, 0.42), (0.62, 3.25, 0.21), M_SOFA, c=R, bevel=0.04)
box("Armchair back", (0.7, 0.16, 0.45), (0.62, 3.6, 0.62), M_SOFA, c=R, bevel=0.04)
box("Armchair arm", (0.14, 0.7, 0.22), (0.24, 3.25, 0.52), M_SOFA, c=R, bevel=0.04)
# wall art above the sofa
# plant
cyl("Plant pot", 0.16, 0.34, (0.38, 0.42, 0.17), M_POT, c=R)
sphere("Plant leaves", 0.3, (0.38, 0.42, 0.62), M_PLANT, c=R, scale=(1, 1, 1.3), seg=16)
# floor lamp near right front

# ---------------------------------------------------------------- devices
D = "Devices"
# router on a console table at (0.3, 2.0)
box("Router table top", (0.4, 0.7, 0.04), (0.3, 2.0, 0.72), M_WOOD_L, c=D, bevel=0.01)
for dx in (-0.15, 0.15):
    for dy in (-0.3, 0.3):
        box("Router table leg", (0.04, 0.04, 0.7), (0.3 + dx, 2.0 + dy, 0.35), M_WOOD, c=D)
router = empty("ROUTER", (0.3, 2.0, 0.74), c=D)
box("Router body", (0.18, 0.28, 0.05), (0, 0, 0.03), M_WHITE, c=D, parent=router, bevel=0.012)
for i, dy in enumerate((-0.11, 0.0, 0.11)):
    a = cyl("Router antenna", 0.008, 0.2, (-0.07, dy, 0.15), M_WHITE, c=D, parent=router, seg=8)
    a.rotation_euler = (0.0, -0.25 if i != 1 else 0.0, 0.0)
led = box("ROUTER_LED", (0.005, 0.12, 0.008), (0.092, 0, 0.035), alpha_mat("Router LED", (0.2, 0.6, 1, 1), emit=6),
          c=D, parent=router)
led.color = (0.3, 0.7, 1.0, 1.0)

# ESP32 on a small stand at (4.7, 2.0)
cyl("ESP32 stand top", 0.2, 0.03, (4.7, 2.0, 0.7), M_WOOD_L, c=D)
cyl("ESP32 stand pole", 0.025, 0.7, (4.7, 2.0, 0.35), M_DARK, c=D)
cyl("ESP32 stand base", 0.16, 0.02, (4.7, 2.0, 0.01), M_DARK, c=D)
esp = empty("ESP32", (4.7, 2.0, 0.72), c=D)
box("ESP32 case", (0.14, 0.22, 0.05), (0, 0, 0.025), alpha_mat("Clear case", (0.85, 0.9, 0.95, 1), mode="pbr"), c=D, parent=esp)
bpy.data.objects["ESP32 case"].color = (0.85, 0.9, 0.95, 0.35)
box("ESP32 pcb", (0.1, 0.18, 0.008), (0, 0, 0.012), M_PCB, c=D, parent=esp)
box("ESP32 chip", (0.05, 0.06, 0.008), (0, 0.03, 0.02), M_CHIP, c=D, parent=esp)
box("ESP32 antenna", (0.08, 0.02, 0.006), (0, 0.075, 0.02), M_DARK, c=D, parent=esp)
box("ESP32 led", (0.01, 0.01, 0.006), (0.03, -0.06, 0.02), M_BLUE_LED, c=D, parent=esp)

# radars on the near wall inner face (y = 0.06), 0.9 m high
for nm, x, accent in (("LD2410C", 1.75, M_TEAL), ("LD2450", 3.25, M_PURPLE)):
    e = empty("RADAR_" + nm, (x, 0.07, 0.9), c=D)
    box(nm + " bracket", (0.2, 0.02, 0.12), (0, 0.0, 0), M_WHITE, c=D, parent=e, bevel=0.006)
    box(nm + " pcb", (0.14, 0.012, 0.07), (0, 0.016, 0), M_PCB_BLUE, c=D, parent=e)
    box(nm + " sensor", (0.06, 0.008, 0.04), (0, 0.024, 0), M_CHIP, c=D, parent=e)
    box(nm + " accent", (0.2, 0.022, 0.012), (0, 0.0, -0.066), accent, c=D, parent=e)


# radar coverage fans on the floor (120 deg, clipped to the room)
def fan_poly(sx, rmax=6.0, n=48):
    pts = [(sx, 0.08)]
    for i in range(n + 1):
        a = math.radians(30 + 120 * i / n)
        dx, dy = math.cos(a), math.sin(a)
        t = rmax
        if dy > 1e-6:
            t = min(t, (3.98 - 0.08) / dy)
        if dx > 1e-6:
            t = min(t, (4.94 - sx) / dx)
        if dx < -1e-6:
            t = min(t, (0.06 - sx) / dx)
        pts.append((sx + dx * t, 0.08 + dy * t))
    return pts


c1 = poly_obj("CONE_LD2410C", fan_poly(1.75), 0.035, M_CONE_T)
c1.color = (0.11, 0.62, 0.46, 0.12)
c2 = poly_obj("CONE_LD2450", fan_poly(3.25), 0.04, M_CONE_P)
c2.color = (0.5, 0.47, 0.87, 0.12)
tint = poly_obj("ROOM_TINT", [(0.07, 0.07), (4.93, 0.07), (4.93, 3.93), (0.07, 3.93)], 0.03, M_TINT)
tint.color = (1, 1, 1, 0.0)
for o in (c1, c2, tint):
    o.visible_shadow = False

# pedestal fan at (4.45, 3.45), facing the room centre
fan = empty("FAN_root", (4.45, 3.45, 0.0), c=D)
fan.rotation_euler = (0, 0, math.atan2(-(2.5 - 4.45), (2.0 - 3.45)))
cyl("Fan base", 0.18, 0.03, (0, 0, 0.015), M_FAN_D, c=D, parent=fan)
cyl("Fan pole", 0.02, 1.05, (0, 0, 0.55), M_FAN, c=D, parent=fan)
head = empty("FAN_head", (0, 0, 1.1), parent=fan, c=D)
sphere("Fan motor", 0.07, (0, -0.06, 0), M_FAN_D, c=D, parent=head, scale=(1, 1.4, 1))
rotor = empty("FAN_rotor", (0, 0.05, 0), parent=head, c=D)
for i in range(3):
    piv = empty("Fan blade pivot", (0, 0, 0), parent=rotor, c=D)
    piv.rotation_euler = (0, 2 * math.pi * i / 3, 0)
    b = sphere("Fan blade", 0.1, (0.11, 0, 0), M_FAN, c=D, parent=piv, scale=(1.0, 0.12, 0.5), seg=16)
    b.rotation_euler = (0.35, 0, 0)
sphere("Fan hub", 0.035, (0, 0.01, 0), M_FAN_D, c=D, parent=rotor)
g1 = torus("Fan guard", 0.24, 0.008, M_FAN, c=D)
g1.parent = head
g1.location = (0, 0.04, 0)
g1.rotation_euler = (math.pi / 2, 0, 0)

# ---------------------------------------------------------------- other rooms (simple, clean)
H = "House"
box("Living sofa", (2.2, 0.85, 0.45), (-2.6, 3.45, 0.225), M_SOFA2, c=H, bevel=0.05)
box("Living sofa back", (2.2, 0.2, 0.4), (-2.6, 3.8, 0.62), M_SOFA2, c=H, bevel=0.05)
box("TV unit", (1.8, 0.4, 0.45), (-2.6, 0.35, 0.225), M_WOOD, c=H, bevel=0.02)
box("TV", (1.3, 0.06, 0.75), (-2.6, 0.35, 0.85), M_DARK, c=H, bevel=0.01)
box("Living rug", (2.4, 1.6, 0.012), (-2.6, 2.0, 0.02), M_RUG, c=H)
box("Living table", (1.0, 0.6, 0.06), (-2.6, 2.1, 0.4), M_WOOD_L, c=H, bevel=0.01)
box("Kitchen counter", (3.6, 0.6, 0.9), (-2.6, 6.65, 0.45), M_WHITE, c=H, bevel=0.02)
box("Kitchen top", (3.62, 0.62, 0.04), (-2.6, 6.65, 0.92), M_DARK, c=H)
box("Dining table", (1.4, 0.9, 0.05), (-2.4, 5.3, 0.74), M_WOOD_L, c=H, bevel=0.01)
for dx in (-0.6, 0.6):
    for dy in (-0.35, 0.35):
        box("Dining leg", (0.05, 0.05, 0.72), (-2.4 + dx, 5.3 + dy, 0.36), M_WOOD, c=H)
box("Bed", (1.6, 2.0, 0.45), (2.8, 5.9, 0.225), M_WOOD, c=H, bevel=0.03)
box("Mattress", (1.55, 1.95, 0.2), (2.8, 5.88, 0.55), M_BED, c=H, bevel=0.06)
box("Pillow", (1.2, 0.35, 0.12), (2.8, 6.65, 0.7), M_WHITE, c=H, bevel=0.05)
box("Wardrobe", (1.2, 0.6, 2.0), (0.8, 6.6, 1.0), M_WOOD_L, c=H, bevel=0.02)

# ---------------------------------------------------------------- exterior trees + fence
E = "Exterior"
for i, (x, y, s) in enumerate([(-7.5, -3, 1.2), (-8.5, 3.5, 1.4), (-7.2, 8.6, 1.1), (10.5, 1.0, 1.3),
                               (8.6, 4.0, 1.0), (7.6, 9.0, 1.4), (1.5, 10.5, 1.2), (-3.0, 10.8, 1.0)]):
    cyl("Tree trunk", 0.12 * s, 1.2 * s, (x, y, 0.6 * s), M_TRUNK, c=E, seg=10)
    sphere("Tree crown", 0.9 * s, (x, y, 1.9 * s), M_LEAF, c=E, scale=(1, 1, 1.15), seg=14)
for i, x in enumerate([-6.0, -5.2, -0.6]):
    sphere("Bush", 0.45, (x, -1.0 if x > -5 else 1.0, 0.25), M_LEAF, c=E, scale=(1.3, 1, 0.75), seg=12)

# ---------------------------------------------------------------- people (faceless mannequins)
P = "People"


def build_person(i, pid=None, m=None, P=P):
    pid = pid or "P%d" % (i + 1)
    m = m or M_PERSON[i]
    root = empty(pid + "_root", (1.0 + i, 1.5, 0), c=P)
    pel = empty(pid + "_pelvis", (0, 0, 0.95), parent=root, c=P)
    sphere(pid + "_hipsM", 0.13, (0, 0, -0.02), m, c=P, parent=pel, scale=(1.3, 0.85, 0.8))
    sp = empty(pid + "_spine", (0, 0, 0.04), parent=pel, c=P)
    capsule(pid + "_torsoM", 0.15, 0.56, m, sp, (0, 0, 0.58), P, scale=(1.2, 0.78, 1))
    nk = empty(pid + "_neck", (0, 0, 0.56), parent=sp, c=P)
    cyl(pid + "_neckM", 0.045, 0.1, (0, 0, 0.04), M_PERSON_J, c=P, parent=nk, seg=12)
    sphere(pid + "_headM", 0.105, (0, 0.0, 0.18), m, c=P, parent=nk, scale=(0.92, 1.0, 1.15))
    for side, sx in (("L", -1), ("R", 1)):
        sh = empty(pid + "_sh" + side, (sx * 0.215, 0, 0.47), parent=sp, c=P)
        sphere(pid + "_shM" + side, 0.06, (0, 0, 0), M_PERSON_J, c=P, parent=sh, seg=12)
        capsule(pid + "_uarm" + side, 0.05, 0.3, m, sh, (0, 0, 0), P)
        el = empty(pid + "_el" + side, (0, 0, -0.29), parent=sh, c=P)
        capsule(pid + "_farm" + side, 0.043, 0.27, m, el, (0, 0, 0), P)
        sphere(pid + "_hand" + side, 0.048, (0, 0.0, -0.29), M_PERSON_J, c=P, parent=el, seg=12)
        hp = empty(pid + "_hip" + side, (sx * 0.095, 0, -0.05), parent=pel, c=P)
        capsule(pid + "_thigh" + side, 0.072, 0.44, m, hp, (0, 0, 0), P)
        kn = empty(pid + "_kn" + side, (0, 0, -0.43), parent=hp, c=P)
        sphere(pid + "_knM" + side, 0.058, (0, 0, 0), M_PERSON_J, c=P, parent=kn, seg=12)
        capsule(pid + "_shin" + side, 0.056, 0.42, m, kn, (0, 0, 0), P)
        box(pid + "_foot" + side, (0.09, 0.22, 0.06), (0, 0.05, -0.43), M_PERSON_J, c=P, parent=kn, bevel=0.02)
    return root


for i in range(3):
    build_person(i)

# ---------------------------------------------------------------- next room (people working, seen through the wall)
NR = "NextRoom"
M_NFLOOR = mat("Next room floor", hexc("#1E2530"), 0.6)
M_NPERSON = mat("Next room person", hexc("#DCE3EC"), 0.35, spec=0.5)
box("Next room floor", (4.3, 3.88, 0.02), (-2.2, 2.0, 0.02), M_NFLOOR, c=NR)
for j, (dy, nm) in enumerate(((1.0, "N1"), (2.7, "N2"))):
    box("Next desk top", (0.7, 1.2, 0.04), (-0.5, dy, 0.74), M_WOOD_L, c=NR, bevel=0.01)
    for lx in (-0.8, -0.2):
        for ly in (-0.55, 0.55):
            box("Next desk leg", (0.04, 0.04, 0.72), (lx, dy + ly, 0.36), M_WOOD, c=NR)
    box("Next monitor", (0.04, 0.55, 0.34), (-0.3, dy, 1.0), M_DARK, c=NR, bevel=0.01)
    box("Next screen", (0.005, 0.5, 0.29), (-0.325, dy, 1.0), M_ROOM_MARK, c=NR)
    box("Next keyboard", (0.16, 0.42, 0.02), (-0.62, dy, 0.77), M_WHITE, c=NR, bevel=0.005)
    box("Next chair seat", (0.48, 0.48, 0.06), (-1.2, dy, 0.45), M_FAN_D, c=NR, bevel=0.02)
    box("Next chair back", (0.06, 0.46, 0.5), (-1.44, dy, 0.78), M_FAN_D, c=NR, bevel=0.02)
    cyl("Next chair pole", 0.025, 0.42, (-1.2, dy, 0.21), M_DARK, c=NR)
    r = build_person(j, pid=nm, m=M_NPERSON, P=NR)
    r.location = (-1.2, dy, 0.0)
    r.rotation_euler = (0, 0, -math.pi / 2)

# cat
C = "Cat"
cat = empty("CAT_root", (3.5, 1.2, 0), c=C)
rig = empty("CAT_rig", (0, 0, 0), parent=cat, c=C)
sphere("CAT_body", 0.11, (0, 0, 0.23), M_CAT, c=C, parent=rig, scale=(0.95, 1.9, 0.9))
sphere("CAT_head", 0.075, (0, 0.21, 0.33), M_CAT, c=C, parent=rig, scale=(1.0, 0.95, 0.9))
sphere("CAT_snout", 0.03, (0, 0.27, 0.315), M_CAT_D, c=C, parent=rig, scale=(1.2, 1, 0.8), seg=10)
for sx in (-1, 1):
    e = cone("CAT_ear", 0.028, 0.0, 0.06, (sx * 0.04, 0.21, 0.4), M_CAT_D, c=C, parent=rig, seg=4)
    e.rotation_euler = (0, sx * 0.2, 0)
tail = empty("CAT_tail", (0, -0.2, 0.26), parent=rig, c=C)
t = capsule("CAT_tailM", 0.022, 0.3, M_CAT_D, tail, (0, 0, 0), C)
tail.rotation_euler = (-2.4, 0, 0)
for nm, x, y in (("FL", -0.055, 0.13), ("FR", 0.055, 0.13), ("BL", -0.055, -0.13), ("BR", 0.055, -0.13)):
    lg = empty("CAT_leg" + nm, (x, y, 0.2), parent=rig, c=C)
    capsule("CAT_legM" + nm, 0.026, 0.2, M_CAT, lg, (0, 0, 0), C)

# ---------------------------------------------------------------- WiFi wave pools
F = "FX"
for i in range(6):
    w = sphere("WAVE_%d" % i, 1.0, (0.3, 2.0, 0.9), M_WAVE, c=F, seg=40)
    w.color = (0.22, 0.54, 0.87, 0.0)
    w.visible_shadow = False
    w.hide_viewport = True
for i in range(8):
    e = torus("ECHO_%d" % i, 1.0, 0.025, M_ECHO, c=F)
    e.color = (0.5, 0.75, 1.0, 0.0)
    e.visible_shadow = False
    e.hide_viewport = True

# ---------------------------------------------------------------- light + camera
sun_d = bpy.data.lights.new("Sun", "SUN")
sun_d.energy = 2.2
sun_d.angle = math.radians(12)
sun_d.color = (1.0, 0.98, 0.95)
sun = bpy.data.objects.new("Sun", sun_d)
link(sun, "Base")
sun.rotation_euler = (math.radians(38), math.radians(8), math.radians(28))
fill_d = bpy.data.lights.new("Room fill", "AREA")
fill_d.energy = 550
fill_d.size = 5.0
fill_d.color = (0.92, 0.95, 1.0)
fill = bpy.data.objects.new("Room fill", fill_d)
link(fill, "Room")
fill.location = (2.5, 2.0, 3.6)
try:
    fill_d.use_shadow = False
except Exception:
    pass

cam_d = bpy.data.cameras.new("Camera")
cam = bpy.data.objects.new("Camera", cam_d)
link(cam, "Base")
cam.location = (7.2, -6.5, 7.5)
cam.rotation_euler = (math.radians(55), 0, math.radians(26))
sc.camera = cam

# ---------------------------------------------------------------- runtime script as a registered text block
txt = bpy.data.texts.new("wifi_sim_runtime.py")
with open(RUNTIME_PY, encoding="utf-8") as f:
    txt.write(f.read())
txt.use_module = True
readme = bpy.data.texts.new("READ_ME_FIRST.txt")
readme.write(
    "WiFi CSI + mmWave Intrusion Detection - interactive simulation (DEMO DATA, not real results)\n\n"
    "1. If Blender shows 'Automatic execution of Python scripts is disabled', click 'Allow Execution'\n"
    "   (or: Scripting tab > wifi_sim_runtime.py > Run Script).\n"
    "2. Put the mouse over the 3D view and press P (or the Start button in the N panel, tab 'WiFi Sim').\n"
    "3. Press K for the key guide.\n")

bpy.context.view_layer.layer_collection.children["NextRoom"].hide_viewport = True
for o in bpy.data.objects:
    o.select_set(False)
bpy.ops.wm.save_as_mainfile(filepath=OUT, compress=True)
print("SAVED", OUT, len(bpy.data.objects), "objects")
