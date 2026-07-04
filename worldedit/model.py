from nbt.nbt import *
from struct import *
import numpy as np

class Model:
    def __init__(self, name, filename, blockid=5, y_chunksize = 256):
        self.blockid = blockid
        self.max_schem_y = y_chunksize
        self.name = name
        self.filename = filename
        self._get_coords()
        self.nbts = []

    def _get_coords(self):
        max_x = max_y = max_z = 0
        min_x = min_y = min_z = float("inf")
        self.coords = set()

        max_x = max_y = max_z = 0
        min_x = min_y = min_z = float("inf")
        with open(self.filename, "r") as f:
            for line in f:
                x, y, z = list(map(int, line.split(",")))[0:3]
                self.coords.add((x,y,z))
                max_x = max(max_x, x)
                max_y = max(max_y, y)
                max_z = max(max_z, z)
                min_x = min(min_x, x)
                min_y = min(min_y, y)
                min_z = min(min_z, z)

        self.width = max_x - min_x + 1
        self.height = max_y - min_y + 1
        self.length = max_z - min_z + 1

        self.shape = (self.width, self.height, self.length)

        self.num_schematics = self.height // self.max_schem_y + 1

        adjusted_coords = set()
        for x,y,z in self.coords:
            adjusted_coords.add((x - min_x, y - min_y, z - min_z))
        self.coords = adjusted_coords

    def _setup_block_and_metadata(self, y_level):
        block_byte_array = TAG_Byte_Array(name="Blocks")
        data_byte_array = TAG_Byte_Array(name="Data")

        height = min(self.max_schem_y, self.height - self.max_schem_y * y_level)
        cubes = self.width * height * self.length

        blocks = np.zeros(cubes,  dtype=np.byte)
        data = np.zeros(cubes,  dtype=np.byte)
        for (x, y, z) in self.coords:
            if y // self.max_schem_y == y_level:
                y_val = y % self.max_schem_y
                blocks[(y_val * self.length + z) * self.width + x] = self.blockid

        block_byte_array.value = bytearray(blocks)
        data_byte_array.value = bytearray(data)

        return [block_byte_array, data_byte_array]

    def _setup_tile_entity_data(self, y_level):
        return TAG_List(name="TileEntities",  type=TAG_List)


    def _constuct_nbts(self):

        for y_level in range(self.num_schematics):
            nbtfile = NBTFile()
            nbtfile.name = "Schematic"
            # Length is z
            # Width is x
            # (Y×length + Z)×width + X

            blockdata = self._setup_block_and_metadata(y_level)
            tile_entities = self._setup_tile_entity_data(y_level)
            nbtfile.tags.extend(blockdata)
            nbtfile.tags.append(TAG_String(name="Materials", value="Alpha"))
            nbtfile.tags.append(TAG_List(name="Entities", type=TAG_List))
            nbtfile.tags.append(tile_entities)
            nbtfile.tags.append(TAG_Short(name="Length", value=self.length))
            nbtfile.tags.append(TAG_Short(name="Width", value=self.width))
            nbtfile.tags.append(TAG_Short(name="Height", value=min(self.max_schem_y, self.height - self.max_schem_y * y_level)))
            self.nbts.append(nbtfile)
        
    def write_schematics(self, path_to_schematic_folder):
        if not self.nbts:
            self._constuct_nbts()
        for i, nbtf in enumerate(self.nbts):
            nbtf.write_file("{}/{}_{}.schematic".format(path_to_schematic_folder, self.name, i))

class ColorModel(Model):

    def __init__(self, name, filename, blockid=4786, y_chunksize=256):
        super().__init__(name, filename, blockid, y_chunksize)
        self.FACES = ["North", "South", "East", "West", "Up", "Down"]
        self._get_colors()


    def _setup_block_and_metadata(self, y_level):
        block_byte_array = TAG_Byte_Array(name="Blocks")
        data_byte_array = TAG_Byte_Array(name="Data")
        additional_byte_data = TAG_Byte_Array(name="AddBlocks")

        height = min(self.max_schem_y, self.height - self.max_schem_y * y_level)
        cubes = self.width * height * self.length

        blocks = np.zeros(cubes,  dtype=np.byte)
        data = np.zeros(cubes,  dtype=np.byte)
        add_data = np.zeros(cubes // 2 + 1,  dtype=np.byte)
        for (x, y, z) in self.coords:
            if y // self.max_schem_y == y_level:
                y_val = y % self.max_schem_y
                idx = (y_val * self.length + z) * self.width + x
                blocks[idx] = self.blockid

                nibbles = add_data[idx // 2]

                if idx % 2 == 1:
                    nibbles &= 0x0F; # Clear out the upper nibble
                    nibbles |= ((1 << 4) & 0xF0); # OR in the desired mask
                else:
                    nibbles &= 0xF0; # Clear out the lower nibble
                    nibbles |= (1 & 0x0F); # OR in the desired mask

                add_data[idx // 2] = nibbles

        block_byte_array.value = bytearray(blocks)
        data_byte_array.value = bytearray(data)
        additional_byte_data.value = bytearray(add_data)

        return [block_byte_array, data_byte_array, additional_byte_data]
    
    def _get_colors(self):
        max_x = max_y = max_z = 0
        min_x = min_y = min_z = float("inf")
        self.colors = {}

        max_x = max_y = max_z = 0
        min_x = min_y = min_z = float("inf")
        with open(self.filename, "r") as f:
            for line in f:
                x, y, z, r, g, b = list(map(int, line.split(",")))
                decimal_color = (r << 16) + (g << 8) + b
                self.colors[(x,y,z)] = decimal_color | -(2 ** 24)
                max_x = max(max_x, x)
                max_y = max(max_y, y)
                max_z = max(max_z, z)
                min_x = min(min_x, x)
                min_y = min(min_y, y)
                min_z = min(min_z, z)

        self.width = max_x - min_x + 1
        self.height = max_y - min_y + 1
        self.length = max_z - min_z + 1

        self.shape = (self.width, self.height, self.length)

        self.num_schematics = self.height // self.max_schem_y + 1
        print(min_x, max_x, min_y, max_y, min_z, max_z)
        adjusted_colors = {}
        for x,y,z in self.colors:
            #print(self.colors)
            adjusted_colors[(x - min_x, y - min_y, z - min_z)] = self.colors[(x,y,z)]
        self.colors = adjusted_colors


    def _generate_canvas_compound_tag(self, x, y, z, color):
        container = TAG_Compound()
        painted_block_state = TAG_Compound(name='paintedBlockState')
    
        painted_block_state.tags.append(TAG_Byte(name='Meta', value=0))
        painted_block_state.tags.append(TAG_String(name='Id', value="minecraft:cobblestone"))
        container.tags.append(painted_block_state)

        container.tags.append(TAG_String(name="id", value="openblocks:canvas"))
        container.tags.append(TAG_Int(name="x", value=x))
        container.tags.append(TAG_Int(name="y", value=y))
        container.tags.append(TAG_Int(name="z", value=z))

        for face in self.FACES:
            stencil = TAG_Compound(name='stencils{}'.format(face))
            col = TAG_Int(name="Background", value = color)
            layers = TAG_List(name="Layers", type=TAG_String)
            stencil.tags.extend([col, layers])
            container.tags.append(stencil)

        return container

    def _setup_tile_entity_data(self, y_level):
        tile_entity_list = TAG_List(name="TileEntities",  type=TAG_Compound)

        for (x, y, z) in self.coords:
            if y // self.max_schem_y == y_level:
                y_val = y % self.max_schem_y
                tag = self._generate_canvas_compound_tag(x, y_val, z, self.colors[(x, y, z)])
                tile_entity_list.append(tag)

        return tile_entity_list
