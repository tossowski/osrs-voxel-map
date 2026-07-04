import bpy
import math
import bmesh
import numpy as np
import os
from mathutils import Vector
from mathutils.interpolate import poly_3d_calc
from bpy.types import Scene, Mesh, MeshPolygon, Image




# Retexturing
#bpy.ops.mesh.uv_texture_add()
# bpy.ops.uv.smart_project(island_margin=0.06)

def intersects_box(triangle, box_center, box_extents):
    X, Y, Z = 0, 1, 2

    # Translate triangle as conceptually moving AABB to origin
    v0 = triangle[0] - box_center
    v1 = triangle[1] - box_center
    v2 = triangle[2] - box_center

    # Compute edge vectors for triangle
    f0 = triangle[1] - triangle[0]
    f1 = triangle[2] - triangle[1]
    f2 = triangle[0] - triangle[2]

    ## region Test axes a00..a22 (category 3)

    # Test axis a00
    a00 = np.array([0, -f0[Z], f0[Y]])
    p0 = np.dot(v0, a00)
    p1 = np.dot(v1, a00)
    p2 = np.dot(v2, a00)
    r = box_extents[Y] * abs(f0[Z]) + box_extents[Z] * abs(f0[Y])
    if (max(-max(p0, p1, p2), min(p0, p1, p2))) > r:
        return False

    # Test axis a01
    a01 = np.array([0, -f1[Z], f1[Y]])
    p0 = np.dot(v0, a01)
    p1 = np.dot(v1, a01)
    p2 = np.dot(v2, a01)
    r = box_extents[Y] * abs(f1[Z]) + box_extents[Z] * abs(f1[Y])
    if (max(-max(p0, p1, p2), min(p0, p1, p2))) > r:
        return False

    # Test axis a02
    a02 = np.array([0, -f2[Z], f2[Y]])
    p0 = np.dot(v0, a02)
    p1 = np.dot(v1, a02)
    p2 = np.dot(v2, a02)
    r = box_extents[Y] * abs(f2[Z]) + box_extents[Z] * abs(f2[Y])
    if (max(-max(p0, p1, p2), min(p0, p1, p2))) > r:
        return False

    # Test axis a10
    a10 = np.array([f0[Z], 0, -f0[X]])
    p0 = np.dot(v0, a10)
    p1 = np.dot(v1, a10)
    p2 = np.dot(v2, a10)
    r = box_extents[X] * abs(f0[Z]) + box_extents[Z] * abs(f0[X])
    if (max(-max(p0, p1, p2), min(p0, p1, p2))) > r:
        return False

    # Test axis a11
    a11 = np.array([f1[Z], 0, -f1[X]])
    p0 = np.dot(v0, a11)
    p1 = np.dot(v1, a11)
    p2 = np.dot(v2, a11)
    r = box_extents[X] * abs(f1[Z]) + box_extents[Z] * abs(f1[X])
    if (max(-max(p0, p1, p2), min(p0, p1, p2))) > r:
        return False

    # Test axis a12
    a11 = np.array([f2[Z], 0, -f2[X]])
    p0 = np.dot(v0, a11)
    p1 = np.dot(v1, a11)
    p2 = np.dot(v2, a11)
    r = box_extents[X] * abs(f2[Z]) + box_extents[Z] * abs(f2[X])
    if (max(-max(p0, p1, p2), min(p0, p1, p2))) > r:
        return False

    # Test axis a20
    a20 = np.array([-f0[Y], f0[X], 0])
    p0 = np.dot(v0, a20)
    p1 = np.dot(v1, a20)
    p2 = np.dot(v2, a20)
    r = box_extents[X] * abs(f0[Y]) + box_extents[Y] * abs(f0[X])
    if (max(-max(p0, p1, p2), min(p0, p1, p2))) > r:
        return False

    # Test axis a21
    a21 = np.array([-f1[Y], f1[X], 0])
    p0 = np.dot(v0, a21)
    p1 = np.dot(v1, a21)
    p2 = np.dot(v2, a21)
    r = box_extents[X] * abs(f1[Y]) + box_extents[Y] * abs(f1[X])
    if (max(-max(p0, p1, p2), min(p0, p1, p2))) > r:
        return False

    # Test axis a22
    a22 = np.array([-f2[Y], f2[X], 0])
    p0 = np.dot(v0, a22)
    p1 = np.dot(v1, a22)
    p2 = np.dot(v2, a22)
    r = box_extents[X] * abs(f2[Y]) + box_extents[Y] * abs(f2[X])
    if (max(-max(p0, p1, p2), min(p0, p1, p2))) > r:
        return False

    ## endregion

    ## region Test the three axes corresponding to the face normals of AABB b (category 1)

    # Exit if...
    # ... [-extents.X, extents.X] and [min(v0.X,v1.X,v2.X), max(v0.X,v1.X,v2.X)] do not overlap
    if max(v0[X], v1[X], v2[X]) < -box_extents[X] or min(v0[X], v1[X], v2[X]) > box_extents[X]:
        return False

    # ... [-extents.Y, extents.Y] and [min(v0.Y,v1.Y,v2.Y), max(v0.Y,v1.Y,v2.Y)] do not overlap
    if max(v0[Y], v1[Y], v2[Y]) < -box_extents[Y] or min(v0[Y], v1[Y], v2[Y]) > box_extents[Y]:
        return False

    # ... [-extents.Z, extents.Z] and [min(v0.Z,v1.Z,v2.Z), max(v0.Z,v1.Z,v2.Z)] do not overlap
    if max(v0[Z], v1[Z], v2[Z]) < -box_extents[Z] or min(v0[Z], v1[Z], v2[Z]) > box_extents[Z]:
        return False

    ## endregion

    ## region Test separating axis corresponding to triangle face normal (category 2)

    plane_normal = np.cross(f0, f1)
    plane_distance = np.dot(plane_normal, v0)

    # Compute the projection interval radius of b onto L(t) = b.c + t * p.n
    r = box_extents[X] * abs(plane_normal[X]) + box_extents[Y] * abs(plane_normal[Y]) + box_extents[Z] * abs(plane_normal[Z])

    # Intersection occurs when plane distance falls within [-r,+r] interval
    if plane_distance > r:
        return False

    ## endregion

    return True

def getUVPixelColor(mesh:Mesh, face_idx:int, point:Vector, image_index):
    """ get RGBA value for point in UV image at specified face index
    mesh     -- target mesh (must be uv unwrapped)
    face_idx -- index of face in target mesh to grab texture color from
    point    -- location (in 3D space on the specified face) to grab texture color from
    image    -- UV image used as texture for 'mesh' object
    """
    image = images[image_index]
    pix = pixels[image_index]
    # ensure image contains at least one pixel
    assert image is not None and image.pixels is not None and len(image.pixels) > 0
    # get closest material using UV map
    scn = bpy.context.scene
    face = mesh.polygons[face_idx]
    # get uv coordinate based on nearest face intersection
    uv_coord = getUVCoord(mesh, face, point, image)
    # retrieve rgba value at uv coordinate
    rgba = getPixel(image, uv_coord, pix)
    return rgba


def getUVCoord(mesh:Mesh, face:MeshPolygon, point:Vector, image:Image):
    """ returns UV coordinate of target point in source mesh image texture
    mesh  -- mesh data from source object
    face  -- face object from mesh
    point -- coordinate of target point on source mesh
    image -- image texture for source mesh
    """
    # get active uv layer data
    uv_layer = mesh.uv_layers.active
    assert uv_layer is not None # ensures mesh has a uv map
    uv = uv_layer.data
    # get 3D coordinates of face's vertices
    lco = [mesh.vertices[i].co for i in face.vertices]
    # get uv coordinates of face's vertices
    luv = [uv[i].uv for i in face.loop_indices]
    # calculate barycentric weights for point
    lwts = poly_3d_calc(lco, point)
    # multiply barycentric weights by uv coordinates
    uv_loc = sum((p*w for p,w in zip(luv,lwts)), Vector((0,0)))
    # ensure uv_loc is in range(0,1)
    # TODO: possibly approach this differently? currently, uv verts that are outside the image are wrapped to the other side
    uv_loc = Vector((uv_loc[0] % 1, uv_loc[1] % 1))
    # convert uv_loc in range(0,1) to uv coordinate
    image_size_x, image_size_y = image.size
    x_co = round(uv_loc.x * (image_size_x - 1))
    y_co = round(uv_loc.y * (image_size_y - 1))
    uv_coord = (x_co, y_co)

    # return resulting uv coordinate
    return Vector(uv_coord)


# reference: https://svn.blender.org/svnroot/bf-extensions/trunk/py/scripts/addons/uv_bake_texture_to_vcols.py
def getPixel(img, uv_coord, uv_pixels):
    """ get RGBA value for specified coordinate in UV image
    pixels    -- list of pixel data from UV texture image
    uv_coord  -- UV coordinate of desired pixel value
    """
    #uv_pixels = img.pixels # Accessing pixels directly is quite slow. Copy to new array and pass as an argument for massive performance-gain if you plan to run this function many times on the same image (img.pixels[:]).
    pixelNumber = (img.size[0] * int(uv_coord.y)) + int(uv_coord.x)
    r = uv_pixels[pixelNumber*4 + 0]
    g = uv_pixels[pixelNumber*4 + 1]
    b = uv_pixels[pixelNumber*4 + 2]
    a = uv_pixels[pixelNumber*4 + 3]
    return (r, g, b, a)

finished = []
for filename in os.listdir("C:/Users/tosso/Desktop/Code/ComputerCraftProjects/osrs"):
    region_id = int(filename.split(".")[0])
    finished.append(region_id)
print(finished)
#min_pokemon_height = float("inf")
#max_pokemon_height = 0
#with open("C:/Users/tosso/Desktop/Code/ComputerCraftProjects/pokemon.csv") as f:
#    header = f.readline().split(",")
#    for line in f:
#        line = line.split(",")
#        name = line[header.index("Name")]
#        pnames.append(name)
#        ob = bpy.context.scene.objects[name]       # Get the object
#        bpy.ops.object.select_all(action='DESELECT') # Deselect all objects
#        bpy.context.view_layer.objects.active = ob   # Make the pokemon the active object 
#        ob.select_set(True)                          # Select the pokemon


#        so = bpy.context.active_object
#        min_pokemon_height = min(min_pokemon_height, so.dimensions.y)
#        max_pokemon_height = max(max_pokemon_height, so.dimensions.y)


eps = 0.0001


for obj in bpy.context.scene.objects: 
    if obj.name.startswith('region'):
        region_id = int(obj.name.split("_")[-1])
        if region_id in finished:
            print(f"Already did region {region_id} so skipping...")
            continue
        bpy.context.view_layer.objects.active = obj.children[0]
        ob = bpy.context.active_object
    else:
        continue
    
    print("Starting {}".format(region_id))

    images = {}
    pixels = {}

    #ob = bpy.context.scene.objects[name]       # Get the object
    bpy.ops.object.select_all(action='DESELECT') # Deselect all objects
    bpy.context.view_layer.objects.active = ob   # Make the pokemon the active object 
    ob.select_set(True)                          # Select the pokemon


    so = bpy.context.active_object
    original_position = np.array([so.location[0], so.location[1], so.location[2]])
    
    for i, mat in enumerate(so.material_slots):
        for node in mat.material.node_tree.nodes:
            if node.name == 'Principled BSDF':
                try:
                    image = node.inputs[0].links[0].from_node.image
                    images[i] = image
                    pixels[i] = image.pixels[:]
                except:
                    print(f"Tried to get texture for material {i} but seems to not exist")


    so.scale.x = 1
    so.scale.y = 1
    so.scale.z = 1


    v = 81.9 / 255

    # Origin should already be at corner of chunk
    so.location[0] = 0
    so.location[1] = 0
    so.location[2] = 0
    
    bpy.context.scene.cursor.location = (0.0, 0.0, -0.001)
    bpy.ops.object.origin_set(type='ORIGIN_CURSOR', center='MEDIAN')
 
    so.location[0] = 0
    so.location[1] = 0
    so.location[2] = 0

    #bpy.ops.object.origin_set(type='ORIGIN_CURSOR', center='MEDIAN')
    mesh = so.data



    bpy.ops.object.editmode_toggle()
    bpy.ops.mesh.select_all(action='SELECT')
    bm = bmesh.from_edit_mesh(mesh)
    extents = np.array([v / 2 - eps , v / 2 - eps, v / 2 - eps])

    voxels = set()

    num_faces = len(bm.faces)
    for abc, f in enumerate(bm.faces):
        if abc % 1000 == 0:
#            if len(voxels) > 10000:
#                break
            print("Finished {} faces out of {}".format(abc, num_faces))
    
        v1, v2, v3 = f.verts[0].co, f.verts[1].co, f.verts[2].co
        xmin = min(v1[0], v2[0], v3[0])
        ymin = min(v1[1], v2[1], v3[1])
        zmin = min(v1[2], v2[2], v3[2])
        xmax = (max(v1[0], v2[0], v3[0]))
        ymax = (max(v1[1], v2[1], v3[1]))
        zmax = (max(v1[2], v2[2], v3[2]))
        
        
        xmin = v * (xmin // v)
        ymin = v * (ymin // v)
        zmin = v * (zmin // v)
        xmax = v * (xmax // v) + v
        ymax = v * (ymax // v) + v
        zmax = v * (zmax // v) + v
        
        numx = (xmax - xmin + eps) // v + 1
        numy = (ymax - ymin + eps) // v + 1
        numz = (zmax - zmin + eps) // v + 1
        
        for i in np.linspace(xmin, xmax, numx):
            for j in np.linspace(ymin, ymax, numy):
                for k in np.linspace(zmin, zmax, numz):
                    pos = np.array([i + v/2, j + v/2, k + v/2])
                    if intersects_box(np.array([v1,v2,v3]), pos, extents):
                        voxels.add((int(i/v + eps), int(j/v + eps), int(k/v + eps)))
                    
    print("Discovered {} voxels for region {}".format(len(voxels), region_id))
    bpy.ops.object.mode_set(mode = 'OBJECT')
    M = so.matrix_world.inverted()
    
    total = 0
    model_minx = model_miny = model_minz = float("inf")
    model_maxx = model_maxy = model_maxz = 0
    
    model_minx = min((x[0] for x in voxels))
    model_miny = 0
    model_minz = min((x[2] for x in voxels))
    
    model_maxx = max((x[0] for x in voxels))
    model_maxy = 255
    model_maxz = max((x[2] for x in voxels))
    with open("C:/Users/tosso/Desktop/Code/ComputerCraftProjects/osrs/{}.txt".format(region_id), "w") as fil:
        for i, j, k in voxels:
            p = M @ Vector((i * v + v/2, j * v + v/2, k * v + v/2))
            face_idx = so.closest_point_on_mesh(p)[-1]
            image_idx = so.data.polygons[face_idx].material_index
            
            rgba = so.data.vertex_colors["Col"].data[face_idx * 3].color # Times three because mesh is triangulated, so vertex index = face index * 3
            r, g, b, a = rgba
            if r == 1 and g == 1 and b == 1:
                try:
                    r,g,b,a = getUVPixelColor(mesh, face_idx, p, image_idx)
                except:
                    print("Couldn't look up color from texture image so defaulting to white ... ")
                
            if a < 0.8 or i > 255 or j > 255:
                continue
            total += 1

      
            fil.write("{},{},{},{},{},{}\n".format(i,k,model_maxy - j, int(r * 255), int(g * 255), int(b * 255)))
    
    print("Wrote {} voxels".format(total))
    mode = "a"
    #if num == 0:
    #    mode = "w"
#    with open("C:/Users/tosso/Desktop/Code/ComputerCraftProjects/pokemonshapes.txt", mode) as fil:
#        fil.write("{},{},{},{}\n".format(name, model_maxx - model_minx + 1, model_maxy - model_miny + 1, model_maxz-model_minz + 1))
    
    print("Region {} has shape ({},{},{})".format(region_id, model_maxx - model_minx + 1, model_maxz-model_minz + 1, model_maxy - model_miny + 1))
    #bpy.ops.object.origin_set(type='GEOMETRY_ORIGIN', center='MEDIAN')
    
    
    bpy.context.scene.cursor.location = (0.0, 0.0, 0.001)
    bpy.ops.object.origin_set(type='ORIGIN_CURSOR', center='MEDIAN')
    
    so.location[0] = original_position[0]
    so.location[1] = original_position[1]
    so.location[2] = original_position[2]
    
    
#    
#    path_to_model = "C:/Users/tosso/Desktop/Code/ComputerCraftProjects/osrs/{}.txt".format(name)
#    path_to_save = "/mnt/c/Users/tosso/AppData/Roaming/.minecraft/config/worldedit/schematics"
#                
#    # Get the current directory
#    original_dir = os.getcwd()

#    # Change directory to the new one
#    new_dir = 'C:/Users/tosso/Desktop/Code/ComputerCraftProjects'
#    os.chdir(new_dir)

#    # Run the Python script
#    os.system(f'python makeSchematic.py {name} {path_to_model} {path_to_save}')

#    # Change back to the original directory
#    os.chdir(original_dir)