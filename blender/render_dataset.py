"""
Render a denoising dataset with Blender Cycles.

For each sample it builds a random procedural scene and renders it twice:
  1. NOISY render (low spp) with OIDN enabled and denoising passes stored, which yields:
       - Noisy Image      -> network input
       - Denoising Albedo -> auxiliary input
       - Denoising Normal -> auxiliary input
       - Combined         -> Blender's OIDN result (real-world baseline, free!)
  2. CLEAN render (high spp, no denoiser) -> ground-truth target

Each render is saved as a multilayer EXR. Run extract_passes.py afterwards to
convert them into one compact .npz file per sample for PyTorch.

Usage (from a terminal):
  blender -b -P blender/render_dataset.py -- --out data/raw --num 200 --start 0

Useful flags:
  --res 256          image size (square)
  --noisy-spp 4      samples for noisy render
  --clean-spp 512    samples for clean render
  --device GPU       GPU or CPU (GPU auto-falls back to CPU if unavailable)
  --start N          index of first sample (use different ranges on different machines)
"""

import argparse
import math
import os
import random
import sys

import bpy
from mathutils import Vector


# --------------------------------------------------------------------------- #
# Argument parsing (Blender passes its own args; ours come after "--")
# --------------------------------------------------------------------------- #
def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/raw")
    p.add_argument("--num", type=int, default=10)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--res", type=int, default=256)
    p.add_argument("--noisy-spp", type=int, default=4)
    p.add_argument("--clean-spp", type=int, default=512)
    p.add_argument("--device", default="GPU", choices=["GPU", "CPU"])
    return p.parse_args(argv)


# --------------------------------------------------------------------------- #
# Render setup
# --------------------------------------------------------------------------- #
def setup_device(scene, want_gpu):
    """Enable the best available GPU backend; fall back to CPU."""
    scene.cycles.device = "CPU"
    if not want_gpu:
        print("[render] Using CPU")
        return
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
        except TypeError:
            continue  # backend not supported by this build
        gpus = [d for d in prefs.devices if d.type != "CPU"]
        if gpus:
            for d in prefs.devices:
                d.use = d.type != "CPU"
            scene.cycles.device = "GPU"
            print(f"[render] Using GPU via {backend}: {[d.name for d in gpus]}")
            return
    print("[render] No GPU found, using CPU")


def setup_render(scene, res):
    scene.render.engine = "CYCLES"
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.cycles.use_adaptive_sampling = False  # uniform noise is easier to learn
    scene.cycles.max_bounces = 8
    scene.cycles.caustics_reflective = True
    scene.cycles.caustics_refractive = True
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "Standard"  # keep values linear-ish

    scene.render.use_compositing = True
    view_layer = scene.view_layers[0]
    view_layer.cycles.denoising_store_passes = True  # albedo + normal + noisy image


# Compositor File Output: one EXR per pass. Output key -> Render Layers socket.
PASSES = {
    "oidn": "Image",               # Combined (= OIDN-denoised when denoising is on)
    "noisy": "Noisy Image",        # raw low-spp render
    "albedo": "Denoising Albedo",
    "normal": "Denoising Normal",
}


def setup_compositor(scene, tmp_dir):
    """Wire Render Layers -> File Output. Handles Blender 4.x and 5.x APIs."""
    if hasattr(scene, "compositing_node_group"):  # Blender 5.0+
        tree = bpy.data.node_groups.new("dataset_comp", "CompositorNodeTree")
        scene.compositing_node_group = tree
    else:  # Blender 4.x
        scene.use_nodes = True
        tree = scene.node_tree
        tree.nodes.clear()

    rl = tree.nodes.new("CompositorNodeRLayers")
    rl.scene = scene
    fo = tree.nodes.new("CompositorNodeOutputFile")

    if hasattr(fo, "file_output_items"):  # Blender 5.0+
        fo.format.media_type = "IMAGE"
        fo.directory = tmp_dir
        fo.file_name = ""
        for key, sock in PASSES.items():
            fo.file_output_items.new("VECTOR" if "Normal" in sock else "RGBA", key)
    else:  # Blender 4.x
        fo.base_path = tmp_dir
        fo.file_slots.clear()
        for key in PASSES:
            fo.file_slots.new(key)
        try:  # 4.x wants a Composite node for the tree to execute
            comp = tree.nodes.new("CompositorNodeComposite")
            tree.links.new(rl.outputs["Image"], comp.inputs["Image"])
        except RuntimeError:
            pass

    fo.format.file_format = "OPEN_EXR"
    fo.format.color_depth = "16"  # half float: plenty for training, half the disk
    fo.format.exr_codec = "ZIP"
    for key, sock in PASSES.items():
        tree.links.new(rl.outputs[sock], fo.inputs[key])


# --------------------------------------------------------------------------- #
# Random scene generation
# --------------------------------------------------------------------------- #
def clear_scene():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for coll in (bpy.data.meshes, bpy.data.materials, bpy.data.lights,
                 bpy.data.cameras, bpy.data.worlds):
        for block in list(coll):
            coll.remove(block)


def random_color(rng, sat_range=(0.2, 0.9), val_range=(0.2, 0.9)):
    import colorsys
    h = rng.random()
    s = rng.uniform(*sat_range)
    v = rng.uniform(*val_range)
    r, g, b = colorsys.hsv_to_rgb(h, s, v)
    return (r, g, b, 1.0)


def make_material(rng, name):
    """Random Principled BSDF: diffuse, glossy, metal, or glass, optionally textured."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")

    kind = rng.choices(["diffuse", "glossy", "metal", "glass"],
                       weights=[0.4, 0.3, 0.2, 0.1])[0]
    bsdf.inputs["Base Color"].default_value = random_color(rng)
    bsdf.inputs["Roughness"].default_value = {
        "diffuse": rng.uniform(0.6, 1.0),
        "glossy": rng.uniform(0.05, 0.4),
        "metal": rng.uniform(0.05, 0.5),
        "glass": rng.uniform(0.0, 0.1),
    }[kind]
    bsdf.inputs["Metallic"].default_value = 1.0 if kind == "metal" else 0.0
    if kind == "glass":
        bsdf.inputs["Transmission Weight"].default_value = 1.0
        bsdf.inputs["IOR"].default_value = rng.uniform(1.3, 1.6)

    # 50% chance of a procedural texture -> fine detail the denoiser must preserve
    if kind != "glass" and rng.random() < 0.5:
        tex_type = rng.choice(["ShaderNodeTexChecker", "ShaderNodeTexNoise",
                               "ShaderNodeTexVoronoi", "ShaderNodeTexWave"])
        tex = nodes.new(tex_type)
        tex.inputs["Scale"].default_value = rng.uniform(2.0, 25.0)
        ramp = nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].color = random_color(rng)
        ramp.color_ramp.elements[1].color = random_color(rng)
        out_name = "Color" if tex_type == "ShaderNodeTexChecker" else "Fac"
        if tex_type == "ShaderNodeTexVoronoi":
            out_name = "Distance"
        links.new(tex.outputs[out_name], ramp.inputs["Fac"])
        links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def add_primitive(rng, i):
    kind = rng.choice(["cube", "sphere", "cylinder", "torus", "monkey", "cone", "ico"])
    loc = (rng.uniform(-2.5, 2.5), rng.uniform(-2.5, 2.5), 0.0)
    scale = rng.uniform(0.4, 1.1)
    ops = bpy.ops.mesh
    if kind == "cube":
        ops.primitive_cube_add(size=1.5)
    elif kind == "sphere":
        ops.primitive_uv_sphere_add(radius=0.8, segments=48, ring_count=24)
    elif kind == "cylinder":
        ops.primitive_cylinder_add(radius=0.6, depth=1.5, vertices=48)
    elif kind == "torus":
        ops.primitive_torus_add(major_radius=0.8, minor_radius=0.3)
    elif kind == "monkey":
        ops.primitive_monkey_add(size=1.4)
    elif kind == "cone":
        ops.primitive_cone_add(radius1=0.8, depth=1.5, vertices=48)
    else:
        ops.primitive_ico_sphere_add(radius=0.8, subdivisions=1)
    obj = bpy.context.active_object
    obj.scale = (scale, scale, scale)
    obj.rotation_euler = (rng.uniform(0, 0.3), rng.uniform(0, 0.3), rng.uniform(0, 2 * math.pi))
    # rest the object on the floor
    bpy.context.view_layer.update()
    min_z = min((obj.matrix_world @ Vector(c)).z for c in obj.bound_box)
    obj.location = (loc[0], loc[1], -min_z)
    if kind in ("sphere", "cylinder", "torus", "monkey", "cone"):
        bpy.ops.object.shade_smooth()
    obj.data.materials.append(make_material(rng, f"mat_{i}"))
    return obj


def add_lights(rng):
    n = rng.randint(1, 3)
    for i in range(n):
        kind = rng.choices(["AREA", "POINT", "SPOT"], weights=[0.6, 0.25, 0.15])[0]
        light = bpy.data.lights.new(f"light_{i}", type=kind)
        light.color = random_color(rng, sat_range=(0.0, 0.3), val_range=(1.0, 1.0))[:3]
        if kind == "AREA":
            light.energy = rng.uniform(200, 1000)
            light.size = rng.uniform(0.3, 3.0)  # small area lights = harder noise
        elif kind == "POINT":
            light.energy = rng.uniform(300, 1500)
            light.shadow_soft_size = rng.uniform(0.05, 0.5)
        else:
            light.energy = rng.uniform(500, 2000)
            light.spot_size = rng.uniform(0.6, 1.4)
        obj = bpy.data.objects.new(f"light_{i}", light)
        bpy.context.collection.objects.link(obj)
        theta = rng.uniform(0, 2 * math.pi)
        r = rng.uniform(2.5, 6.0)
        obj.location = (r * math.cos(theta), r * math.sin(theta), rng.uniform(2.5, 6.0))
        look_at(obj, Vector((0, 0, 0.5)))


def setup_world(rng):
    world = bpy.data.worlds.new("world")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = random_color(rng, (0.0, 0.4), (0.3, 1.0))
    bg.inputs["Strength"].default_value = rng.uniform(0.02, 0.6)  # dim scenes = harder


def look_at(obj, target):
    direction = target - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def add_camera(rng):
    cam_data = bpy.data.cameras.new("camera")
    cam_data.lens = rng.uniform(28, 60)
    cam = bpy.data.objects.new("camera", cam_data)
    bpy.context.collection.objects.link(cam)
    theta = rng.uniform(0, 2 * math.pi)
    elev = rng.uniform(math.radians(10), math.radians(50))
    dist = rng.uniform(6.0, 10.0)
    cam.location = (dist * math.cos(theta) * math.cos(elev),
                    dist * math.sin(theta) * math.cos(elev),
                    dist * math.sin(elev))
    look_at(cam, Vector((rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5), 0.5)))
    bpy.context.scene.camera = cam


def build_scene(rng):
    clear_scene()
    bpy.ops.mesh.primitive_plane_add(size=30)
    floor = bpy.context.active_object
    floor.data.materials.append(make_material(rng, "floor"))
    for i in range(rng.randint(2, 6)):
        add_primitive(rng, i)
    add_lights(rng)
    setup_world(rng)
    add_camera(rng)


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
def render_passes(scene, tmp_dir, spp, denoise, seed):
    """Render once; return {pass_key: path_to_exr} found in tmp_dir."""
    for f in os.listdir(tmp_dir):
        os.remove(os.path.join(tmp_dir, f))
    scene.cycles.samples = spp
    scene.cycles.seed = seed
    scene.cycles.use_denoising = denoise
    if denoise:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
        scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    bpy.ops.render.render(write_still=False)
    found = {}
    for f in os.listdir(tmp_dir):  # 4.x appends frame numbers, 5.x doesn't
        for key in PASSES:
            if f.startswith(key) and f.endswith(".exr"):
                found[key] = os.path.join(tmp_dir, f)
    return found


def main():
    args = parse_args()
    out = os.path.abspath(args.out)
    tmp_dir = os.path.join(out, "_tmp")
    os.makedirs(tmp_dir, exist_ok=True)
    scene = bpy.context.scene
    setup_render(scene, args.res)
    setup_device(scene, args.device == "GPU")
    setup_compositor(scene, tmp_dir)

    for idx in range(args.start, args.start + args.num):
        name = f"scene{idx:05d}"
        final = {k: os.path.join(out, f"{name}_{k}.exr")
                 for k in ("noisy", "albedo", "normal", "oidn", "clean")}
        if all(os.path.exists(p) for p in final.values()):
            print(f"[render] {name} exists, skipping")
            continue  # makes the script safe to restart after a crash
        rng = random.Random(idx)  # same index -> same scene, reproducible
        build_scene(rng)

        # 1) Noisy render: keep noisy, albedo, normal, and OIDN result
        got = render_passes(scene, tmp_dir, args.noisy_spp, denoise=True, seed=idx)
        missing = [k for k in PASSES if k not in got]
        if missing:
            raise RuntimeError(f"Passes not written: {missing}. Files: {os.listdir(tmp_dir)}")
        for key in PASSES:
            os.replace(got[key], final[key])

        # 2) Clean render: only the Combined image is the ground truth
        got = render_passes(scene, tmp_dir, args.clean_spp, denoise=False, seed=idx + 100000)
        os.replace(got["oidn"], final["clean"])
        print(f"[render] finished {name}")


if __name__ == "__main__":
    main()
