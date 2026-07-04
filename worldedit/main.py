from nbt import *
from util import get_closest_color_id, get_default_chunk
import shutil
import os
import numpy as np
import io
from tqdm import tqdm
import zipfile
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--model_file", type=str, default="./torus_24x7x24.txt")
args = parser.parse_args()

start_x, start_y, start_z = 0,4,0
model_file = args.model_file
#model_file = "charmander_144x175x230.txt"
world_name = "world"
region_folder = f"C:/Users/tosso/curseforge/minecraft/Instances/VoxelProgram/saves/{world_name}/region3d"
start_id = 253

data_to_write = {}

with open(model_file, 'r') as input_file:
    total_lines = sum(1 for _ in input_file)

print("Reading Model ...")
with open(model_file, "r") as f:
    with tqdm(total=total_lines, desc='Processing', unit='lines') as pbar:
        for line in f:
            line = line[:-1]
            x,y,z,r,g,b = [int(x) for x in line.split(", ")]
            y += start_y
            x += start_x
            z += start_z
            region_x, region_y, region_z = x // 256, y // 256, z // 256
            chunk_x, chunk_y, chunk_z = x // 16, y // 16, z // 16
            if (region_x, region_y, region_z) not in data_to_write:
                data_to_write[(region_x, region_y, region_z)] = {}
            if (chunk_x, chunk_y, chunk_z) not in data_to_write[(region_x, region_y, region_z)] :
                data_to_write[(region_x, region_y, region_z)][(chunk_x, chunk_y, chunk_z)] = []
            data_to_write[(region_x, region_y, region_z)][(chunk_x, chunk_y, chunk_z)].append((x % 16, y % 16, z % 16, get_closest_color_id(r,g,b)))

            #data_to_write[(region_x, region_y, region_z)][(chunk_x, chunk_y, chunk_z)].append((x % 16, y % 16, z % 16, 10))
            pbar.update(1)

print("Creating Minecraft World ...")
zip_file_path = "./defaultworld.zip"
destination_folder =  f"C:/Users/tosso/curseforge/minecraft/Instances/VoxelProgram/saves/{world_name}"

with zipfile.ZipFile(zip_file_path, 'r') as zip_ref:
    zip_ref.extractall(destination_folder)


lengths = []
for region_file in tqdm(data_to_write):
    region_file_path = os.path.join(region_folder, f"{region_file[0]}.{region_file[1]}.{region_file[2]}.3dr")
    # if os.path.exists(region_file_path):
    #     MCRReader = MCRFileReader(open(region_file_path, "rb+"))
    # else:
    source_file =  "./default.3dr"  # Replace with the source file's name
    destination_file = region_file_path   # Replace with the desired new name
    shutil.copy(source_file, destination_file)
    MCRReader = MCRFileReader(open(region_file_path, "rb+"))
    for chunk in tqdm(data_to_write[region_file]):
        bytes = get_default_chunk()
        #print(f"Before: {len(bytes)}")
        data = BytesIO(bytes)
        reader = NBTFileReader(data, is_gzip=True)
        
        #reader = MCRReader.load_chunk(0,0,0)
                
        # Actually setting the block to not be air
        dict1 = reader.read_all()
        blocks = np.frombuffer(dict1[1]['Level']['Sections'][0]['Blocks'], dtype=np.uint8)
        blocks = blocks.astype(np.uint16)
        blocks = blocks.reshape((16,16,16))

        # Block metadata for color
        dat = np.frombuffer(dict1[1]['Level']['Sections'][0]['Data'], dtype=np.uint8)
        dat = dat.reshape((16,16,8))
        data_expanded = np.empty((16,16,16), dtype=np.uint8)
        data_expanded[:,:,::2] = dat & 0x0F
        data_expanded[:,:,1::2] = (dat & 0xF0) >> 4

        # Add data
        add = np.zeros_like(data_expanded, dtype=np.uint8)


        for voxel in data_to_write[region_file][chunk]:
            x,y,z,id = voxel
            block_id = (253 + id // 16) % 255
            block_id = 5
            
            blocks[y,z,x] = 0
            data_expanded[y, z, x] = 2
            add[y, z, x] = 1 # if id >= 32 else 0
            
        meta = np.zeros_like(dat, dtype=np.uint8)
        meta = data_expanded[:, :, ::2] | (data_expanded[:, :, 1::2] << 4)
        meta = meta.flatten().tobytes()

        add_final = np.zeros_like(dat, dtype=np.uint8)
        add_final = add[:, :, ::2] | (add[:, :, 1::2] << 4)
        add_final = add_final.flatten().tobytes()

        dict1[1]['Level']['Sections'][0]['Blocks'] = blocks.astype(np.uint8).flatten().tobytes()
        dict1[1]['Level']['Sections'][0]['Data'] = meta
        dict1[1]['Level']['Sections'][0]['Add'] = add_final
        dict1[1]['Level']['x'] = chunk[0]
        dict1[1]['Level']['y'] = chunk[1] 
        dict1[1]['Level']['z'] = chunk[2]
        dict1[1]['Level']['populated'] = 0
        dict1[1]['Level']['fullyPopulated'] = 0
        #print(dict1[1]['Level']['Sections'][0])

        #dict1[1]['Level']['LightingInfo']['LastHeightMap'] = tuple([4] * 256)
        dict1[1]['Level']['Entities'] = [] 
        d = reader.generate_byte_representation(dict1)
        compressed_data = io.BytesIO()
        with gzip.GzipFile(fileobj=compressed_data, mode='wb') as f:
            f.write(d)
        compressed_bytes = compressed_data.getvalue()
        #print(f"After: {len(compressed_bytes)}")
        lengths.append(len(compressed_bytes))
        #print(chunk)
        MCRReader.write_chunk(*chunk,compressed_bytes)

print(max(lengths), min(lengths))
