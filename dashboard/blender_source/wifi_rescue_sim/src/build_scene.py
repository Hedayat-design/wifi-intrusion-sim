# Builds WiFi_Rescue_Sim.blend headless:
#   blender -b --factory-startup --python build_scene.py -- <runtime.py> <out.blend>
# A two-storey college block that collapses; the pieces store their intact and collapsed
# transforms, the runtime animates between them.
import bpy
import bmesh
import json
import math
import random
import sys
from mathutils import Vector, Matrix, Euler
from mathutils.bvhtree import BVHTree

argv = sys.argv[sys.argv.index("--") + 1:]
RUNTIME_PY, OUT = argv[0], argv[1]

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.name = "WiFi Rescue Sim"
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

world = bpy.data.worlds.new("Night sky")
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
        nt.links.new(info.outputs["Color"], sh.inputs["Color"])
    else:
        sh = nt.nodes.new("ShaderNodeBsdfPrincipled")
        sh.inputs["Base Color"].default_value = color
        sh.inputs["Roughness"].default_value = 0.75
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


def link(o, c):
    coll(c).objects.link(o)
    return o


def empty(name, loc=(0, 0, 0), parent=None, c="People"):
    o = bpy.data.objects.new(name, None)
    o.empty_display_size = 0.05
    link(o, c)
    if parent:
        o.parent = parent
    o.location = loc
    return o


def mesh_obj(name, bm, m=None, parent=None, loc=(0, 0, 0), c="Base", smooth=False):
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


def add_box(bm, size, center=(0, 0, 0)):
    ret = bmesh.ops.create_cube(bm, size=1.0)
    for v in ret["verts"]:
        v.co.x = v.co.x * size[0] + center[0]
        v.co.y = v.co.y * size[1] + center[1]
        v.co.z = v.co.z * size[2] + center[2]


def box(name, size, loc, m, c="Base", parent=None, origin_bottom=False, bevel=0.0):
    bm = bmesh.new()
    add_box(bm, size, (0, 0, size[2] / 2 if origin_bottom else 0))
    o = mesh_obj(name, bm, m, parent, loc, c)
    if bevel > 0:
        md = o.modifiers.new("bevel", "BEVEL")
        md.width = bevel
        md.segments = 2
        md.limit_method = "ANGLE"
    return o


def sphere(name, r, loc, m, c="People", parent=None, scale=(1, 1, 1), seg=24):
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


def cyl(name, r, h, loc, m, c="Base", parent=None, seg=24, rot=(0, 0, 0)):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=seg, radius1=r, radius2=r, depth=h)
    o = mesh_obj(name, bm, m, parent, loc, c)
    o.rotation_euler = rot
    return o


def torus(name, R, r, m, c="FX", seg=48, mseg=8):
    bm = bmesh.new()
    verts = []
    for i in range(seg):
        a = 2 * math.pi * i / seg
        ring = []
        for j in range(mseg):
            b = 2 * math.pi * j / mseg
            ring.append(bm.verts.new(((R + r * math.cos(b)) * math.cos(a), (R + r * math.cos(b)) * math.sin(a),
                                      r * math.sin(b))))
        verts.append(ring)
    for i in range(seg):
        for j in range(mseg):
            bm.faces.new((verts[i][j], verts[(i + 1) % seg][j], verts[(i + 1) % seg][(j + 1) % mseg],
                          verts[i][(j + 1) % mseg]))
    return mesh_obj(name, bm, m, None, (0, 0, 0), c, smooth=True)


# ---------------------------------------------------------------- materials
M_GROUND = mat("Ground", hexc("#0D1117"), 0.95, spec=0.2)
M_PLINTH = mat("Plinth", hexc("#1E242E"), 0.8)
M_ROAD = mat("Road", hexc("#171C24"), 0.9)
M_LINE = mat("Road line", hexc("#5C6878"), 0.6)
M_CONC = alpha_mat("Concrete (x-ray fade)", hexc("#E3E8EF"), mode="pbr")
M_WHITE = mat("White plastic", hexc("#F7F9FC"), 0.3)
M_DARK = mat("Dark", hexc("#1C2129"), 0.5)
M_BLD = mat("Campus block", hexc("#DCE2EA"), 0.8)
M_BLD_WIN = mat("Campus window", hexc("#2E5C8F"), 0.2, emit=0.6)
M_TRUNK = mat("Trunk", hexc("#3B4350"), 0.9)
M_LEAF = mat("Leaves", hexc("#3F6F80"), 0.9)
M_BLUE = mat("Blue accent", hexc("#378ADD"), 0.35, emit=1.5)
M_BLUE_LED = mat("LED blue", hexc("#5AB0FF"), 0.3, emit=8.0)
M_HELMET = mat("Helmet", hexc("#2F7FD6"), 0.3, spec=0.7)
M_PAD = mat("Safe zone pad", hexc("#1B3D66"), 0.7)
M_CROSS = mat("Safe zone cross", hexc("#F4F7FB"), 0.5, emit=0.4)
M_PERSON = mat("Person", hexc("#F2F5F9"), 0.32, spec=0.6)
M_TRAPPED = mat("Person (trapped)", hexc("#F7F9FC"), 0.35, emit=0.45)
M_PERSON_J = mat("Person joints", hexc("#AEB8C6"), 0.4)
M_WAVE = alpha_mat("WiFi wave", hexc("#378ADD"), emit=2.0, fresnel=True)
M_ECHO = alpha_mat("WiFi echo", hexc("#7FB8F0"), emit=3.0)
M_DUST = alpha_mat("Dust", hexc("#B9C2CE"), mode="pbr")

# ---------------------------------------------------------------- ground, campus, roads
box("Ground", (140, 140, 0.2), (0, 0, -0.1), M_GROUND, c="Base")
box("Building plinth", (15.6, 9.6, 0.04), (0, 0, 0.0), M_PLINTH, c="Base")
box("Road", (60, 4.0, 0.02), (0, -10.5, 0.0), M_ROAD, c="Base")
for i in range(12):
    box("Road line", (1.6, 0.12, 0.022), (-27 + i * 5, -10.5, 0.002), M_LINE, c="Base")
E = "Exterior"
for nm, x, y, w, d, h in (("Block B", -22, 4, 10, 8, 6.4), ("Block C", 22, 3, 9, 9, 9.6), ("Library", 0, 20, 16, 7, 6.4)):
    box(nm, (w, d, h), (x, y, 0), M_BLD, c=E, origin_bottom=True)
    floors = int(h / 3.2)
    for f in range(floors):
        for k in range(int(w / 2.4)):
            xx = x - w / 2 + 1.4 + k * 2.4
            box(nm + " window", (1.2, 0.06, 1.2), (xx, y - d / 2 - 0.02, f * 3.2 + 1.2), M_BLD_WIN, c=E)
for x, y, s in [(-14, -6, 1.2), (-15, 9, 1.4), (13, -6.5, 1.1), (14.5, 10, 1.3), (-8, 13, 1.0), (8, 13.5, 1.2),
                (-28, -4, 1.3), (29, -3, 1.2), (-10, -14, 1.1), (10, -14, 1.3)]:
    cyl("Tree trunk", 0.14 * s, 1.4 * s, (x, y, 0.7 * s), M_TRUNK, c=E, seg=10)
    sphere("Tree crown", 1.0 * s, (x, y, 2.2 * s), M_LEAF, c=E, scale=(1, 1, 1.15), seg=14)

# safe zone (rescued people go here)
SAFE = (11.5, -6.6)
box("Safe zone pad", (5.0, 3.4, 0.03), (SAFE[0], SAFE[1], 0.0), M_PAD, c="Base")
box("Safe zone cross a", (1.6, 0.45, 0.035), (SAFE[0] - 1.4, SAFE[1], 0.0), M_CROSS, c="Base")
box("Safe zone cross b", (0.45, 1.6, 0.035), (SAFE[0] - 1.4, SAFE[1], 0.0), M_CROSS, c="Base")
for i in range(3):
    sx = SAFE[0] - 0.2 + i * 0.95
    box("Stretcher %d" % (i + 1), (0.6, 1.9, 0.08), (sx, SAFE[1] - 0.2, 0.42), mat("Stretcher", hexc("#2B5E9A"), 0.5), c="Base", bevel=0.02)
    for dx in (-0.25, 0.25):
        for dy in (-0.85, 0.85):
            box("Stretcher leg", (0.04, 0.04, 0.4), (sx + dx, SAFE[1] - 0.2 + dy, 0.2), M_DARK, c="Base")
amb = box("Ambulance", (2.2, 4.6, 2.2), (SAFE[0] + 1.0, SAFE[1] + 3.7, 0.35), M_WHITE, c="Base",
          origin_bottom=True, bevel=0.08)
box("Ambulance stripe", (2.24, 4.64, 0.25), (SAFE[0] + 1.0, SAFE[1] + 3.7, 1.35), M_BLUE, c="Base")
box("Ambulance light", (0.9, 0.3, 0.14), (SAFE[0] + 1.0, SAFE[1] + 1.6, 2.6), M_BLUE_LED, c="Base")
for dx in (-1.1, 1.1):
    for dy in (-1.5, 1.5):
        cyl("Wheel", 0.36, 0.25, (SAFE[0] + 1.0 + dx, SAFE[1] + 3.7 + dy, 0.36), M_DARK, c="Base",
            rot=(0, math.pi / 2, 0))

# ---------------------------------------------------------------- the college block (rubble pieces)
R = "Rubble"
FH = 3.2               # storey height
X0, X1, Y0, Y1 = -7.0, 7.0, -4.0, 4.0
COLS_X = [-7.0, -3.5, 0.0, 3.5, 7.0]
COLS_Y = [-4.0, 0.0, 4.0]
CT = 0.4               # column size
WT = 0.22              # wall thickness
ST = 0.26              # slab thickness
PIECES = []
random.seed(11)

SHADES = {"col": "#A9B5C4", "slab": "#C2CBD7", "wall": "#DCE2EA", "part": "#CED6E0", "desk": "#8FA2B8",
          "debris": "#AEB9C7"}


def piece(name, bm, kind, iloc, irot=(0, 0, 0)):
    o = mesh_obj("RB_" + name, bm, M_CONC, None, iloc, R)
    o.rotation_euler = irot
    c = hexc(SHADES[kind])
    j = random.uniform(-0.03, 0.03)
    o.color = (c[0] + j, c[1] + j, c[2] + j, 1.0)
    o["kind"] = kind
    o["i_loc"] = list(iloc)
    o["i_rot"] = list(irot)
    o["i_scl"] = [1.0, 1.0, 1.0]
    o["c_loc"] = list(iloc)
    o["c_rot"] = list(irot)
    o["c_scl"] = [1.0, 1.0, 1.0]
    o["delay"] = 0.0
    PIECES.append(o)
    return o


def box_bm(size, bottom=False):
    bm = bmesh.new()
    add_box(bm, size, (0, 0, size[2] / 2 if bottom else 0))
    return bm


def panel_bm(w, t, h, hole=True, door=False):
    """Wall panel centred on the origin, width along x, thickness y, height z, with a window or door hole."""
    bm = bmesh.new()
    if not hole:
        add_box(bm, (w, t, h))
        return bm
    if door:
        hw, z0, z1 = 1.0, -h / 2, -h / 2 + 2.1
    else:
        hw, z0, z1 = w * 0.55, -h / 2 + 0.95, -h / 2 + 2.35
    side = (w - hw) / 2
    if z0 > -h / 2 + 1e-3:
        add_box(bm, (w, t, z0 + h / 2), (0, 0, (-h / 2 + z0) / 2))
    add_box(bm, (w, t, h / 2 - z1), (0, 0, (z1 + h / 2) / 2))
    add_box(bm, (side, t, z1 - z0), (-w / 2 + side / 2, 0, (z0 + z1) / 2))
    add_box(bm, (side, t, z1 - z0), (w / 2 - side / 2, 0, (z0 + z1) / 2))
    # window frame (thin blue-white mullion)
    if not door:
        add_box(bm, (0.06, t * 0.5, z1 - z0), (0, 0, (z0 + z1) / 2))
    return bm


U = random.uniform

# columns: lower half stays as a broken stump, upper half falls
for i, x in enumerate(COLS_X):
    for j, y in enumerate(COLS_Y):
        lo = piece("col_lo_%d_%d" % (i, j), box_bm((CT, CT, FH), bottom=True), "col", (x, y, 0.0))
        lo["c_rot"] = [U(-0.22, 0.22), U(-0.22, 0.22), U(-0.3, 0.3)]
        lo["c_scl"] = [1.0, 1.0, U(0.22, 0.5)]
        lo["delay"] = U(0.3, 0.7)
        hi = piece("col_hi_%d_%d" % (i, j), box_bm((CT, CT, FH), bottom=True), "col", (x, y, FH))
        a = U(0, 2 * math.pi)
        hi["c_loc"] = [x + U(-1.2, 1.2), y + U(-1.0, 1.0), U(0.9, 1.6)]
        hi["c_rot"] = [math.pi / 2 + U(-0.25, 0.25), U(-0.2, 0.2), a]
        hi["delay"] = U(0.0, 0.3)

# floor slab (level 1) and roof slab, each cut into 4 x 2 tiles
for lvl, z in ((1, FH), (2, 2 * FH)):
    for i in range(4):
        for j in range(2):
            cx = X0 + 1.75 + i * 3.5
            cy = Y0 + 2.0 + j * 4.0
            p = piece("slab%d_%d_%d" % (lvl, i, j), box_bm((3.5, 4.0, ST)), "slab", (cx, cy, z + ST / 2 - 0.13))
            if lvl == 1:
                p["c_loc"] = [cx + U(-0.35, 0.35), cy + U(-0.35, 0.35), U(0.55, 1.0)]
                p["c_rot"] = [U(-0.22, 0.22), U(-0.22, 0.22), U(-0.12, 0.12)]
                p["delay"] = U(0.25, 0.5)
            else:
                p["c_loc"] = [cx + U(-0.7, 0.7), cy + U(-0.7, 0.7), U(1.35, 2.0)]
                p["c_rot"] = [U(-0.32, 0.32), U(-0.32, 0.32), U(-0.25, 0.25)]
                p["delay"] = U(0.0, 0.2)

# exterior walls (window panels between columns), two storeys
SIDES = []
for i in range(4):
    cx = X0 + 1.75 + i * 3.5
    SIDES.append(("front", (cx, Y0), (0, -1), 3.5 - CT, 0.0))
    SIDES.append(("back", (cx, Y1), (0, 1), 3.5 - CT, 0.0))
for j in range(2):
    cy = Y0 + 2.0 + j * 4.0
    SIDES.append(("left", (X0, cy), (-1, 0), 4.0 - CT, math.pi / 2))
    SIDES.append(("right", (X1, cy), (1, 0), 4.0 - CT, math.pi / 2))
k = 0
for side, (bx, by), (nx, ny), w, rz in SIDES:
    for f in range(2):
        k += 1
        door = side == "front" and f == 0 and abs(bx - (-1.75)) < 0.1
        h = FH - ST
        p = piece("wall_%s_%d" % (side, k), panel_bm(w, WT, h, door=door), "wall",
                  (bx, by, f * FH + h / 2), (0, 0, rz))
        out = random.random() < 0.62
        if out:
            # falls outward and lies flat on the ground (upper storey lands further out, on top)
            dist = h / 2 + 0.15 + f * U(1.0, 1.8)
            if ny != 0:
                rot = [(math.pi / 2 if ny < 0 else -math.pi / 2) + U(-0.18, 0.18), U(-0.12, 0.12), U(-0.15, 0.15)]
            else:
                rot = [(math.pi / 2 if nx > 0 else -math.pi / 2) + U(-0.18, 0.18), U(-0.12, 0.12),
                       math.pi / 2 + U(-0.15, 0.15)]
            p["c_loc"] = [bx + nx * dist + U(-0.4, 0.4) * abs(ny), by + ny * dist + U(-0.4, 0.4) * abs(nx),
                          WT / 2 + 0.03 + f * U(0.15, 0.35)]
            p["c_rot"] = rot
        else:
            # falls inward and leans on the rubble
            dist = U(0.7, 1.7)
            lean = U(0.7, 1.15) * (1 if random.random() < 0.5 else -1)
            if ny != 0:
                rot = [lean * (-ny), U(-0.15, 0.15), U(-0.2, 0.2)]
            else:
                rot = [lean * nx, U(-0.15, 0.15), math.pi / 2 + U(-0.2, 0.2)]
            p["c_loc"] = [bx - nx * dist, by - ny * dist, U(1.1, 1.8)]
            p["c_rot"] = rot
        p["delay"] = U(0.1, 0.6) if f == 1 else U(0.4, 0.9)

# interior partition (x = 0, between classrooms) with doors
for j in range(2):
    cy = Y0 + 2.0 + j * 4.0
    for f in range(2):
        h = FH - ST
        p = piece("part_%d_%d" % (j, f), panel_bm(4.0 - CT, 0.15, h, door=True), "part",
                  (0.0, cy, f * FH + h / 2), (0, 0, math.pi / 2))
        p["c_loc"] = [U(-1.0, 1.0), cy + U(-0.6, 0.6), U(0.9, 1.7)]
        p["c_rot"] = [U(-1.1, 1.1), U(-0.3, 0.3), math.pi / 2 + U(-0.4, 0.4)]
        p["delay"] = U(0.2, 0.7)

# classroom desks
for f in range(2):
    for r_ in range(2):
        for c_ in range(4):
            x = -5.5 + c_ * 1.6 + (7.0 if r_ else 0.0) * 0
            x = [-5.6, -4.0, -2.4, 2.2, 3.8, 5.4][(c_ + r_ * 2) % 6]
            y = -1.6 + r_ * 3.0
            p = piece("desk_%d_%d_%d" % (f, r_, c_), box_bm((1.1, 0.55, 0.75), bottom=True), "desk",
                      (x, y, f * FH + 0.01))
            p["c_loc"] = [x + U(-0.8, 0.8), y + U(-0.8, 0.8), U(0.4, 1.6)]
            p["c_rot"] = [U(-1.5, 1.5), U(-1.5, 1.5), U(-3, 3)]
            p["delay"] = U(0.1, 0.6)

# ---------------------------------------------------------------- trapped people (lying in voids)
VICTIMS = [
    {"id": "V1", "pos": (-4.4, -0.2), "yaw": 0.35},
    {"id": "V2", "pos": (1.6, 2.6), "yaw": 1.75},
    {"id": "V3", "pos": (4.6, -0.6), "yaw": -0.55},
]
BODY_LEN = 1.78


def victim_samples(v):
    x, y = v["pos"]
    a = v["yaw"]
    # body runs from the feet (root) along -y rotated by yaw (see runtime lying pose)
    dx, dy = math.sin(a), -math.cos(a)
    px, py = -dy, dx
    pts = []
    s = -0.25
    while s <= BODY_LEN + 0.3:
        for lat in (-0.55, -0.3, 0.0, 0.3, 0.55):
            pts.append((x + dx * s + px * lat, y + dy * s + py * lat))
        s += 0.2
    return pts


def apply_pose(o, which):
    o.location = Vector(o[which + "_loc"])
    o.rotation_euler = Euler(o[which + "_rot"], "XYZ")
    o.scale = Vector(o[which + "_scl"])


def world_bvh(objs):
    verts, polys = [], []
    for o in objs:
        mw = o.matrix_world
        base = len(verts)
        verts.extend([mw @ v.co for v in o.data.vertices])
        polys.extend([[base + i for i in p.vertices] for p in o.data.polygons])
    return BVHTree.FromPolygons(verts, polys)


for o in PIECES:
    apply_pose(o, "c")
bpy.context.view_layer.update()

# keep a void above each trapped person: lift any piece that comes lower than CLEAR over the body
CLEAR = 0.78
for _ in range(3):
    for o in PIECES:
        bv = world_bvh([o])
        need = 0.0
        for v in VICTIMS:
            for (x, y) in victim_samples(v):
                hit = bv.ray_cast(Vector((x, y, -0.5)), Vector((0, 0, 1)), 20.0)
                if hit[0] is not None and hit[0].z < CLEAR:
                    need = max(need, CLEAR - hit[0].z)
        if need > 0:
            o["c_loc"] = [o["c_loc"][0], o["c_loc"][1], o["c_loc"][2] + need + 0.02]
            apply_pose(o, "c")
            bpy.context.view_layer.update()

# small debris chunks on top of the pile (grow in during the collapse)
bv_all = world_bvh(PIECES)


def surface_z(x, y):
    hit = bv_all.ray_cast(Vector((x, y, 30.0)), Vector((0, 0, -1)), 60.0)
    return hit[0].z if hit[0] is not None else 0.0


for i in range(46):
    x, y = U(-8.0, 8.0), U(-5.2, 5.2)
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=1, radius=1.0)
    s = (U(0.15, 0.45), U(0.15, 0.4), U(0.1, 0.3))
    for vv in bm.verts:
        vv.co.x *= s[0] * U(0.8, 1.2)
        vv.co.y *= s[1] * U(0.8, 1.2)
        vv.co.z *= s[2] * U(0.8, 1.2)
    z = surface_z(x, y)
    p = piece("debris_%d" % i, bm, "debris", (x * 0.6, y * 0.6, 3.0))
    p["i_scl"] = [0.001, 0.001, 0.001]
    p["c_loc"] = [x, y, z + s[2] * 0.6]
    p["c_rot"] = [U(0, 6.3), U(0, 6.3), U(0, 6.3)]
    p["delay"] = U(0.5, 1.2)
    apply_pose(p, "c")
bpy.context.view_layer.update()

# height map of the finished pile (the rescuer walks on it)
bv_all = world_bvh(PIECES)
HX0, HX1, HY0, HY1, HS = -13.0, 13.0, -10.0, 9.0, 0.25
nx_, ny_ = int(round((HX1 - HX0) / HS)) + 1, int(round((HY1 - HY0) / HS)) + 1
hm = []
for j in range(ny_):
    for i in range(nx_):
        x, y = HX0 + i * HS, HY0 + j * HS
        hit = bv_all.ray_cast(Vector((x, y, 30.0)), Vector((0, 0, -1)), 60.0)
        hm.append(round(max(0.0, hit[0].z) if hit[0] is not None else 0.0, 2))
ht = bpy.data.texts.new("rescue_heightmap.json")
ht.write(json.dumps({"x0": HX0, "y0": HY0, "step": HS, "nx": nx_, "ny": ny_, "h": hm}))

# back to the standing building
for o in PIECES:
    apply_pose(o, "i")

# ---------------------------------------------------------------- people (faceless mannequins)
P = "People"


def build_person(pid, root_loc, helmet=False):
    m = M_PERSON if helmet else M_TRAPPED
    root = empty(pid + "_root", root_loc, c=P)
    pel = empty(pid + "_pelvis", (0, 0, 0.95), parent=root, c=P)
    sphere(pid + "_hipsM", 0.13, (0, 0, -0.02), m, c=P, parent=pel, scale=(1.3, 0.85, 0.8))
    sp = empty(pid + "_spine", (0, 0, 0.04), parent=pel, c=P)
    capsule(pid + "_torsoM", 0.15, 0.56, m, sp, (0, 0, 0.58), P, scale=(1.2, 0.78, 1))
    nk = empty(pid + "_neck", (0, 0, 0.56), parent=sp, c=P)
    cyl(pid + "_neckM", 0.045, 0.1, (0, 0, 0.04), M_PERSON_J, c=P, parent=nk, seg=12)
    sphere(pid + "_headM", 0.105, (0, 0.0, 0.18), m, c=P, parent=nk, scale=(0.92, 1.0, 1.15))
    if helmet:
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=12, radius=0.125)
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.co.z < -0.01], context="VERTS")
        mesh_obj(pid + "_helmet", bm, M_HELMET, nk, (0, 0, 0.215), P, smooth=True)
        box(pid + "_helmet_brim", (0.2, 0.08, 0.02), (0, 0.11, 0.2), M_HELMET, c=P, parent=nk)
        box(pid + "_helmet_lamp", (0.05, 0.03, 0.035), (0, 0.13, 0.27), M_BLUE_LED, c=P, parent=nk)
        # vest stripes
        box(pid + "_vest", (0.37, 0.25, 0.05), (0, 0, 0.3), M_BLUE, c=P, parent=sp)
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


for v in VICTIMS:
    r = build_person(v["id"], (v["pos"][0], v["pos"][1], 0.13))
    r.rotation_euler = (math.pi / 2, 0, v["yaw"])

rs = build_person("RS", (-10.5, -7.5, 0.0), helmet=True)
# hand-held Wi-Fi sensing device in the right hand
dev = empty("RS_device", (0, 0.06, -0.33), parent=bpy.data.objects["RS_elR"], c=P)
box("RS_device_body", (0.12, 0.05, 0.2), (0, 0, 0), M_WHITE, c=P, parent=dev, bevel=0.01)
box("RS_device_screen", (0.09, 0.01, 0.1), (0, 0.028, 0.03), M_BLUE_LED, c=P, parent=dev)
for dx in (-0.04, 0.04):
    cyl("RS_device_antenna", 0.007, 0.16, (dx, 0, 0.17), M_WHITE, c=P, parent=dev, seg=8)

# rescue drone (sits beside the rescuer until launched)
dr = empty("DRONE_root", (-9.9, -7.9, 0.0), c=P)
dr.scale = (2.6, 2.6, 2.6)
box("DRONE_body", (0.34, 0.34, 0.1), (0, 0, 0.14), M_WHITE, c=P, parent=dr, bevel=0.03)
box("DRONE_led", (0.14, 0.02, 0.03), (0, 0.18, 0.14), M_BLUE_LED, c=P, parent=dr)
cyl("DRONE_sensor", 0.06, 0.05, (0, 0, 0.07), M_BLUE, c=P, parent=dr, seg=16)
for i, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
    arm = box("DRONE_arm", (0.46, 0.04, 0.03), (sx * 0.16, sy * 0.16, 0.15), M_DARK, c=P, parent=dr)
    arm.rotation_euler = (0, 0, math.atan2(sy, sx))
    box("DRONE_leg", (0.02, 0.02, 0.1), (sx * 0.1, sy * 0.1, 0.05), M_DARK, c=P, parent=dr)
    ro = empty("DRONE_rotor_%d" % i, (sx * 0.32, sy * 0.32, 0.19), parent=dr, c=P)
    cyl("DRONE_motor", 0.03, 0.06, (0, 0, -0.02), M_DARK, c=P, parent=ro, seg=10)
    box("DRONE_blade", (0.38, 0.035, 0.008), (0, 0, 0.015), M_BLUE, c=P, parent=ro)

# ---------------------------------------------------------------- FX pools
F = "FX"
for i in range(6):
    w = sphere("WAVE_%d" % i, 1.0, (0, 0, 1), M_WAVE, c=F, seg=40)
    w.color = (0.22, 0.54, 0.87, 0.0)
    w.visible_shadow = False
    w.hide_viewport = True
for i in range(8):
    e = torus("ECHO_%d" % i, 1.0, 0.03, M_ECHO, c=F)
    e.color = (0.5, 0.75, 1.0, 0.0)
    e.visible_shadow = False
    e.hide_viewport = True
for i in range(14):
    d = sphere("DUST_%d" % i, 1.0, (0, 0, 1), M_DUST, c=F, seg=16)
    d.color = (0.72, 0.76, 0.82, 0.0)
    d.visible_shadow = False
    d.hide_viewport = True

# ---------------------------------------------------------------- lights
sun_d = bpy.data.lights.new("Sun", "SUN")
sun_d.energy = 2.4
sun_d.angle = math.radians(12)
sun_d.color = (1.0, 0.98, 0.95)
sun = bpy.data.objects.new("Sun", sun_d)
link(sun, "Base")
sun.rotation_euler = (math.radians(40), math.radians(10), math.radians(32))
fill_d = bpy.data.lights.new("Site fill", "AREA")
fill_d.energy = 900
fill_d.size = 16.0
fill_d.color = (0.9, 0.94, 1.0)
fill = bpy.data.objects.new("Site fill", fill_d)
link(fill, "Base")
fill.location = (0, -1, 9)
try:
    fill_d.use_shadow = False
except Exception:
    pass

cam_d = bpy.data.cameras.new("Camera")
cam = bpy.data.objects.new("Camera", cam_d)
link(cam, "Base")
cam.location = (16, -24, 16)
cam.rotation_euler = (math.radians(58), 0, math.radians(33))
sc.camera = cam

# ---------------------------------------------------------------- runtime script as a registered text block
txt = bpy.data.texts.new("wifi_rescue_runtime.py")
with open(RUNTIME_PY, encoding="utf-8") as f:
    txt.write(f.read())
txt.use_module = True
readme = bpy.data.texts.new("READ_ME_FIRST.txt")
readme.write(
    "Wi-Fi Rescue Radar - interactive simulation (DEMO DATA, not real results)\n\n"
    "1. If Blender shows 'Automatic execution of Python scripts is disabled', click 'Allow Execution'\n"
    "   (or: Scripting tab > wifi_rescue_runtime.py > Run Script).\n"
    "2. Put the mouse over the 3D view and press P (or the Start button in the N panel, tab 'Rescue Sim').\n"
    "3. Press K for the key guide.\n")

for o in bpy.data.objects:
    o.select_set(False)
bpy.ops.wm.save_as_mainfile(filepath=OUT, compress=True)
print("SAVED", OUT, len(bpy.data.objects), "objects", len(PIECES), "pieces")
