import functools
import gzip
from io import BytesIO
import struct
import zlib
import math

# decorator that turns the first argument from a string into an open file
# handle
def _file_loader(func):
    @functools.wraps(func)
    def wrapper(fileobj, *args):
        if type(fileobj) == str:
            # Is actually a filename
            fileobj = open(fileobj, 'rb', 4096)
        return func(fileobj, *args)
    return wrapper


@_file_loader
def load(fileobj):
    """Reads in the given file as NBT format, parses it, and returns the
    result as a (name, data) tuple.
    """
    return NBTFileReader(fileobj).read_all()


@_file_loader
def load_region(fileobj):
    """Reads in the given file as a MCR region, and returns an object
    for accessing the chunks inside."""
    return MCRFileReader(fileobj)


class CorruptionError(Exception):
    pass


class CorruptRegionError(CorruptionError):
    """An exception raised when the MCRFileReader class encounters an
    error during region file parsing.
    """
    pass


class CorruptChunkError(CorruptionError):
    pass


class CorruptNBTError(CorruptionError):
    """An exception raised when the NBTFileReader class encounters
    something unexpected in an NBT file."""
    pass


class NBTFileReader(object):
    """Low level class that reads the Named Binary Tag format used by Minecraft

    """
    # compile the unpacker's into a classes
    _byte   = struct.Struct("b")
    _short  = struct.Struct(">h")
    _ushort = struct.Struct(">H")
    _int    = struct.Struct(">i")
    _uint   = struct.Struct(">I")
    _long   = struct.Struct(">q")
    _float  = struct.Struct(">f")
    _double = struct.Struct(">d")

    def __init__(self, fileobj, is_gzip=True):
        """Create a NBT parsing object with the given file-like
        object. Setting is_gzip to False parses the file as a zlib
        stream instead."""
        if is_gzip:
            self._file = gzip.GzipFile(fileobj=fileobj, mode='rb')
        else:
            # pure zlib stream -- maybe later replace this with
            # a custom zlib file object?
            data = zlib.decompress(fileobj.read())
            self._file = BytesIO(data)

        self._name_to_tagtype = {'Add': 7}
        # mapping of NBT type ids to functions to read them out
        self._read_tagmap = {
            0: self._read_tag_end,
            1: self._read_tag_byte,
            2: self._read_tag_short,
            3: self._read_tag_int,
            4: self._read_tag_long,
            5: self._read_tag_float,
            6: self._read_tag_double,
            7: self._read_tag_byte_array,
            8: self._read_tag_string,
            9: self._read_tag_list,
            10: self._read_tag_compound,
            11: self._read_tag_int_array,
            12: self._read_tag_long_array,
        }
        
        self._write_tagmap = {
            0: self._write_tag_end,
            1: self._write_tag_byte,
            2: self._write_tag_short,
            3: self._write_tag_int,
            4: self._write_tag_long,
            5: self._write_tag_float,
            6: self._write_tag_double,
            7: self._write_tag_byte_array,
            8: self._write_tag_string,
            9: self._write_tag_list,
            10: self._write_tag_compound,
            11: self._write_tag_int_array,
            12: self._write_tag_long_array,
        }

    # These private methods read the payload only of the following types
    def _read_tag_end(self):
        # Nothing to read
        return 0
    
    def _write_tag_end(self):
        return self._byte.pack(0)

    def _read_tag_byte(self):
        byte = self._file.read(1)
        return self._byte.unpack(byte)[0]
    
    def _write_tag_byte(self, data):
        return self._byte.pack(data)

    def _read_tag_short(self):
        bytes = self._file.read(2)
        return self._short.unpack(bytes)[0]
    
    def _write_tag_short(self, data):
        return self._short.pack(data)

    def _read_tag_int(self):
        bytes = self._file.read(4)
        return self._int.unpack(bytes)[0]
    
    def _write_tag_int(self, data):
        return self._int.pack(data)

    def _read_tag_long(self):
        bytes = self._file.read(8)
        return self._long.unpack(bytes)[0]
    
    def _write_tag_long(self, data):
        return self._long.pack(data)

    def _read_tag_float(self):
        bytes = self._file.read(4)
        return self._float.unpack(bytes)[0]
    
    def _write_tag_float(self, data):
        return self._float.pack(data)

    def _read_tag_double(self):
        bytes = self._file.read(8)
        return self._double.unpack(bytes)[0]
    
    def _write_tag_double(self, data):
        return self._double.pack(data)

    def _read_tag_byte_array(self):
        length = self._uint.unpack(self._file.read(4))[0]
        bytes = self._file.read(length)
        return bytes
    
    def _write_tag_byte_array(self, data):
        length = self._uint.pack(len(data))
        return length + data

    def _read_tag_int_array(self):
        length = self._uint.unpack(self._file.read(4))[0]
        int_bytes = self._file.read(length * 4)
        return struct.unpack(">%ii" % length, int_bytes)

    def _write_tag_int_array(self, data):
        length = self._uint.pack(len(data))
        return length + b''.join([self._int.pack(x) for x in data])
    
    def _read_tag_long_array(self):
        length = self._uint.unpack(self._file.read(4))[0]
        long_bytes = self._file.read(length * 8)
        return struct.unpack(">%iq" % length, long_bytes)
    
    def _write_tag_long_array(self, data):
        length = self._uint.pack(len(data))
        return length + b''.join([self._long.pack(x) for x in data])

    def _read_tag_string(self):
        length = self._ushort.unpack(self._file.read(2))[0]
        # Read the string
        string = self._file.read(length)
        # decode it and return
        return string.decode("UTF-8", 'replace')
    
    def _write_tag_string(self, data):
        encoded_string = data.encode("UTF-8")
        encoded_len = len(encoded_string)
        return self._ushort.pack(encoded_len) + encoded_string


    def _read_tag_list(self):
        tagid = self._read_tag_byte()
        #print(f"TAGID: {tagid}")
        length = self._uint.unpack(self._file.read(4))[0]

        read_method = self._read_tagmap[tagid]
        l = [None] * length
        for i in range(length):
            l[i] = read_method()
        return l
    
    def _write_tag_list(self, data):
        tagid = 0
        if len(data) != 0:
            if type(data[0]) == dict:
                tagid = 10
            else:
                tagid = 0
        tagid = self._write_tag_byte(tagid) 
        length = self._uint.pack(len(data))
        ret = tagid + length
 
        for entry in data:
            if type(entry) == dict:
                ret += self._write_tag_compound(entry)
            else:
                ret += self._write_tag_byte(entry)
        return ret
    

    def _read_tag_compound(self):
        # Build a dictionary of all the tag names mapping to their payloads
        tags = {}
        while True:
            # Read a tag
            tagtype = ord(self._file.read(1))
            if tagtype == 0:
                break

            name = self._read_tag_string()
            self._name_to_tagtype[name] = tagtype
            payload = self._read_tagmap[tagtype]()
            tags[name] = payload

        return tags
    
    def _write_tag_compound(self, data):
        ret = b''
        for key, val in data.items():
            tagtype = self._name_to_tagtype[key]
            ret += self._byte.pack(tagtype)
            ret += self._write_tag_string(key)
            ret += self._write_tagmap[tagtype](val)
        ret += self._byte.pack(0)
        return ret

    def generate_byte_representation(self, data):
        return  self._byte.pack(10) + self._write_tag_string('') + self._write_tag_compound(data[1])
        
        
    def read_all(self):
        """Reads the entire file and returns (name, payload)
        name is the name of the root tag, and payload is a dictionary mapping
        names to their payloads

        """
        # Read tag type
        try:
            tagtype = ord(self._file.read(1))
            if tagtype != 10:
                raise Exception("Expected a tag compound")
            # Read the tag name
            name = self._read_tag_string()
            
            
            payload = self._read_tag_compound()
            return (name, payload)
        except (struct.error, ValueError, TypeError, EOFError) as e:
            raise CorruptNBTError("could not parse nbt: %s" % (str(e),))


# For reference, the MCR format is outlined at
# <http://www.minecraftwiki.net/wiki/Beta_Level_Format>
class MCRFileReader(object):
    """A class for reading chunk region files, as introduced in the
    Beta 1.3 update. It provides functions for opening individual
    chunks (as (name, data) tuples), getting chunk timestamps, and for
    listing chunks contained in the file.
    """

    _location_table_format = struct.Struct(">4096I")
    _timestamp_table_format = struct.Struct(">4096i")
    _chunk_header_format = struct.Struct(">I")

    def __init__(self, fileobj):
        """This creates a region object from the given file-like
        object. Chances are you want to use load_region instead."""
        self._file = fileobj

        # read in the location table
        self.location_data = self._file.read(4096 * 4)
        if not len(self.location_data) == 4096 * 4:
            raise CorruptRegionError("invalid location table")
        # read in the timestamp table
        self.timestamp_data = self._file.read(4096 * 4)
        if len(self.timestamp_data) == 4096 * 4:
            self._timestamps = self._timestamp_table_format.unpack(self.timestamp_data)
        else:
            self._timestamps = [0] * 4096
            #raise CorruptRegionError("invalid timestamp table")

        # turn this data into a useful list
        self._locations = list(self._location_table_format.unpack(self.location_data))
        self._location_to_index = {self._locations[i]: i for i in range(len(self._locations))}
        self._chunksizes = [0] * 4096
        self._chunklengths = [0] * 4096
        sorted_locs = sorted(self._locations)

        for i in range(len(sorted_locs) - 1):

            size = (sorted_locs[i + 1] >> 8) * 512 - (sorted_locs[i] >> 8) * 512
            offset = ((sorted_locs[i] >> 8) & 0xFFFFFF) * 512
            self._file.seek(offset)
            header = self._file.read(4)
            val = self._chunk_header_format.unpack(header)
            self._chunklengths[self._location_to_index[sorted_locs[i]]] = val[0] + 4
            self._chunksizes[self._location_to_index[sorted_locs[i]]] = size
        self._chunksizes[-1] = 512
        #self._timestamps = self._timestamp_table_format.unpack(timestamp_data)

    def close(self):
        """Close the region file and free any resources associated
        with keeping it open. Using this object after closing it
        results in undefined behaviour.
        """

        self._file.close()
        self._file = None

    def get_chunks(self):
        """Return an iterator of all chunks contained in this region
        file, as (x, z) coordinate tuples. To load these chunks,
        provide these coordinates to load_chunk()."""

        for x in range(16):
            for y in range(16):
                for z in range(16):
                    if self._locations[int(x * 256 + y * 16 + z)] >> 8 != 0:
                        yield (x, y, z)

    def get_chunk_timestamp(self, x, y, z):
        """Return the given chunk's modification time. If the given
        chunk doesn't exist, this number may be nonsense. Like
        load_chunk(), this will wrap x and z into the range [0, 31].
        """
        x = x % 16
        y = y % 16
        z = z % 16
        return self._timestamps[int(x * 256 + y * 16 + z)]

    def chunk_exists(self, x, y, z):
        """Determines if a chunk exists."""
        x = x % 16
        y = y % 16
        z = z % 16
        return self._locations[int(x * 256 + y * 16 + z)] >> 8 > 0

    def write_chunk(self, x, y, z, data):
        x = x % 16
        y = y % 16
        z = z % 16
        
        location = 0
        idx = int(x * 256 + y * 16 + z)
        # for i, size in enumerate(self._chunksizes):
        #     if size > 512:
        #         print(i, size)
        try:
            location = self._locations[idx]
        except:
            return None

         #print(self._locations)
        offset = (location >> 8) * 512
        length_byte = location & 0xFF
        
        
        if offset <= 0:
            return None
        

        # idx2 = 9 * 256 + 1 * 16 + 3
        # loc2 = self._locations[idx2]
        # print(loc2)
        # self._file.seek(loc2)
        # header = self._file.read(4)
        # length = self._chunk_header_format.unpack(header)
        # print(length)
    
        # Expand space to fit the chunk
        size = len(data) + 4
        
        padding = 0
       # if size > self._chunksizes[idx]:
        if size == 0:

            print("Expanding ...")
            self._file.seek(offset + self._chunksizes[idx])
            remaining_data = self._file.read()
            new_chunk_size = size - (size % 512) + 512
            padding = new_chunk_size - size
            #print("Expanding ...", size, new_chunk_size, padding)

            diff = new_chunk_size - self._chunksizes[idx]
            self._chunksizes[idx] = new_chunk_size
            
            for i in range(len(self._locations)):
                pos = (self._locations[i] >> 8) * 512
                if pos > offset:
                    self._locations[i] = (((pos + diff) // 512) << 8)
            
            self._locations[idx] = ((offset // 512) << 8)
            self._chunklengths[idx] = len(data) + 4

            for i, loc in enumerate(self._locations):
                offset = (loc >> 8) * 512
                length_byte = loc & 0xFF

                #print(idx, i, offset, length_byte, self._chunklengths[i], self._chunksizes[i])
                # print(abcd)
            
        
           # print(abcd)
            location_table = self._location_table_format.pack(*self._locations)
            self._file.seek(0, 0)
            self._file.write(location_table)


            self._file.seek(offset, 0)
            header = self._chunk_header_format.pack(len(data))
            self._file.write(header)
            self._file.write(data)
            self._file.write(b'\x00' * padding)
            self._file.write(remaining_data)
            
        else:
            self._file.seek(offset, 0)
            header = self._chunk_header_format.pack(len(data))
            self._file.write(header)
            self._file.write(data)
        
        
        
            
    def load_chunk(self, x, y, z):
        """Return a (name, data) tuple for the given chunk, or
        None if the given chunk doesn't exist in this region file. If
        you provide an x or z not between 0 and 31, it will be
        modulo'd into this range (x % 32, etc.) This is so you can
        provide chunk coordinates in global coordinates, and still
        have the chunks load out of regions properly."""
        
        x = x % 16
        y = y % 16
        z = z % 16

        location = 0

        try:
            location = self._locations[int(x * 256 + y * 16 + z)]
        except:
            return None
        
        offset = (location >> 8) * 512
        sectors = location & 0xff

        if offset <= 0:
            return None

        # seek to the data
        self._file.seek(offset)

        # read in the chunk data header
        try:
            header = self._file.read(4)
        except OSError as e:
            raise CorruptChunkError("An OSError occurred: {}".format(e.strerror))
        if len(header) != 4:
            raise CorruptChunkError("chunk header is invalid")
        data_length = self._chunk_header_format.unpack(header)[0]
        # figure out the compression
        is_gzip = True

        # turn the rest of the data into a BytesIO object
        # (using data_length - 1, as we already read 1 byte for compression)
        data = self._file.read(data_length)
        if len(data) != data_length:
            raise CorruptRegionError("chunk length is invalid")
        data = BytesIO(data)

        try:
            return NBTFileReader(data, is_gzip=is_gzip)
        except CorruptionError:
            raise
        except Exception as e:
            raise CorruptChunkError("Misc error parsing chunk: " + str(e))
            
            
