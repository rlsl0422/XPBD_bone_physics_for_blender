"""Pure-Python read-only PMX 2.0 parser (no bpy or mathutils dependency)."""

from __future__ import annotations

import logging
import os
import struct


class InvalidFileError(Exception):
    pass


class UnsupportedVersionError(Exception):
    pass


class FileReadStream:
    def __init__(self, path: str, pmx_header: Header | None = None):
        self.__path = path
        self.__fin = open(path, "rb")
        self.__header = pmx_header

    def __enter__(self) -> FileReadStream:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def path(self) -> str:
        return self.__path

    def header(self) -> Header:
        if self.__header is None:
            raise RuntimeError("PMX header has not been initialized")
        return self.__header

    def setHeader(self, pmx_header: Header) -> None:
        self.__header = pmx_header

    def close(self) -> None:
        if self.__fin is not None:
            self.__fin.close()
            self.__fin = None

    def __read(self, size: int) -> bytes:
        data = self.__fin.read(size)
        if len(data) != size:
            raise InvalidFileError(f"Unexpected end of file (needed {size} bytes, got {len(data)})")
        return data

    def __readIndex(self, size: int, typedict: dict[int, str]) -> int:
        if size in typedict:
            (index,) = struct.unpack(typedict[size], self.__read(size))
            return index
        raise ValueError(f"Invalid index byte size: {size}")

    def __readSignedIndex(self, size: int) -> int:
        return self.__readIndex(size, {1: "<b", 2: "<h", 4: "<i"})

    def __readUnsignedIndex(self, size: int) -> int:
        return self.__readIndex(size, {1: "<B", 2: "<H", 4: "<I"})

    def readVertexIndex(self) -> int:
        return self.__readUnsignedIndex(self.header().vertex_index_size)

    def readBoneIndex(self) -> int:
        return self.__readSignedIndex(self.header().bone_index_size)

    def readTextureIndex(self) -> int:
        return self.__readSignedIndex(self.header().texture_index_size)

    def readMorphIndex(self) -> int:
        return self.__readSignedIndex(self.header().morph_index_size)

    def readRigidIndex(self) -> int:
        return self.__readSignedIndex(self.header().rigid_index_size)

    def readMaterialIndex(self) -> int:
        return self.__readSignedIndex(self.header().material_index_size)

    def readInt(self) -> int:
        (v,) = struct.unpack("<i", self.__read(4))
        return v

    def readCount(self) -> int:
        count = self.readInt()
        if count < 0:
            raise InvalidFileError(f"Invalid count value: {count}")
        return count

    def readShort(self) -> int:
        (v,) = struct.unpack("<h", self.__read(2))
        return v

    def readUnsignedShort(self) -> int:
        (v,) = struct.unpack("<H", self.__read(2))
        return v

    def readStr(self) -> str:
        length = self.readInt()
        if length < 0:
            raise InvalidFileError(f"Invalid string length: {length}")
        return self.__read(length).decode(self.header().encoding.charset, errors="replace")

    def readFloat(self) -> float:
        (v,) = struct.unpack("<f", self.__read(4))
        return v

    def readVector(self, size: int) -> tuple[float, ...]:
        return struct.unpack("<" + "f" * size, self.__read(4 * size))

    def readByte(self) -> int:
        (v,) = struct.unpack("<B", self.__read(1))
        return v

    def readBytes(self, length: int) -> bytes:
        return self.__read(length)

    def readSignedByte(self) -> int:
        (v,) = struct.unpack("<b", self.__read(1))
        return v


class Encoding:
    _MAP = {
        0: "utf-16-le",
        1: "utf-8",
    }

    def __init__(self, arg: int | str):
        if isinstance(arg, int) and arg in self._MAP:
            self.index = arg
            self.charset = self._MAP[arg]
        elif isinstance(arg, str):
            for k, v in self._MAP.items():
                if v == arg:
                    self.index = k
                    self.charset = v
                    return
            raise ValueError(f"Invalid charset: {arg}")
        else:
            raise ValueError(f"Invalid encoding argument: {arg!r}")

    def __repr__(self) -> str:
        return f"<Encoding charset {self.charset}>"


class Coordinate:
    def __init__(self, x_axis, z_axis):
        self.x_axis = x_axis
        self.z_axis = z_axis


class Header:
    PMX_SIGN = b"PMX "
    VERSION = 2.0

    def __init__(self):
        self.sign = self.PMX_SIGN
        self.version = 0.0
        self.encoding = Encoding("utf-16-le")
        self.additional_uvs = 0
        self.vertex_index_size = 1
        self.texture_index_size = 1
        self.material_index_size = 1
        self.bone_index_size = 1
        self.morph_index_size = 1
        self.rigid_index_size = 1

    def load(self, fs: FileReadStream) -> None:
        self.sign = fs.readBytes(4)
        if self.sign[:3] != self.PMX_SIGN[:3]:
            raise InvalidFileError(f"Invalid PMX signature: {self.sign!r}")
        self.version = fs.readFloat()
        if abs(self.version - 2.0) > 0.15:
            raise UnsupportedVersionError(f"Unsupported PMX version: {self.version:.1f}")
        globals_count = fs.readByte()
        if globals_count != 8:
            logging.warning("PMX header globals count is %d (expected 8)", globals_count)
        self.encoding = Encoding(fs.readByte())
        self.additional_uvs = fs.readByte()
        self.vertex_index_size = fs.readByte()
        self.texture_index_size = fs.readByte()
        self.material_index_size = fs.readByte()
        self.bone_index_size = fs.readByte()
        self.morph_index_size = fs.readByte()
        self.rigid_index_size = fs.readByte()
        # Skip any extra global bytes on PMX 2.1 variants
        if globals_count > 8:
            fs.readBytes(globals_count - 8)


class Model:
    def __init__(self):
        self.filepath = ""
        self.header: Header | None = None
        self.name = ""
        self.name_e = ""
        self.comment = ""
        self.comment_e = ""
        self.vertices: list[Vertex] = []
        self.faces: list[tuple[int, int, int]] = []
        self.textures: list[Texture] = []
        self.materials: list[Material] = []
        self.bones: list[Bone] = []
        self.morphs: list[Morph] = []
        self.display: list[Display] = []
        self.rigids: list[Rigid] = []
        self.joints: list[Joint] = []

    def load(self, fs: FileReadStream) -> None:
        self.filepath = fs.path()
        self.header = fs.header()
        self.name = fs.readStr()
        self.name_e = fs.readStr()
        self.comment = fs.readStr()
        self.comment_e = fs.readStr()

        num_vertices = fs.readCount()
        self.vertices = []
        for _ in range(num_vertices):
            v = Vertex()
            v.load(fs)
            self.vertices.append(v)

        num_face_indices = fs.readCount()
        self.faces = []
        for _ in range(num_face_indices // 3):
            f1 = fs.readVertexIndex()
            f2 = fs.readVertexIndex()
            f3 = fs.readVertexIndex()
            self.faces.append((f3, f2, f1))

        num_textures = fs.readCount()
        self.textures = []
        for _ in range(num_textures):
            t = Texture()
            t.load(fs)
            self.textures.append(t)

        num_materials = fs.readCount()
        self.materials = []
        for _ in range(num_materials):
            m = Material()
            m.load(fs, num_textures)
            self.materials.append(m)

        num_bones = fs.readCount()
        self.bones = []
        for _ in range(num_bones):
            b = Bone()
            b.load(fs)
            self.bones.append(b)

        num_morph = fs.readCount()
        self.morphs = []
        for _ in range(num_morph):
            self.morphs.append(Morph.create(fs))

        num_disp = fs.readCount()
        self.display = []
        for _ in range(num_disp):
            d = Display()
            d.load(fs)
            self.display.append(d)

        num_rigid = fs.readCount()
        self.rigids = []
        for _ in range(num_rigid):
            r = Rigid()
            r.load(fs)
            self.rigids.append(r)

        num_joints = fs.readCount()
        self.joints = []
        for _ in range(num_joints):
            j = Joint()
            j.load(fs)
            self.joints.append(j)


class Vertex:
    def __init__(self):
        self.co: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.normal: tuple[float, float, float] = (0.0, 1.0, 0.0)
        self.uv: tuple[float, float] = (0.0, 0.0)
        self.additional_uvs: list[tuple[float, float, float, float]] = []
        self.weight: BoneWeight | None = None
        self.edge_scale: float = 1.0

    def load(self, fs: FileReadStream) -> None:
        self.co = fs.readVector(3)
        self.normal = fs.readVector(3)
        self.uv = fs.readVector(2)
        add_n = fs.header().additional_uvs
        self.additional_uvs = [fs.readVector(4) for _ in range(add_n)]
        self.weight = BoneWeight()
        self.weight.load(fs)
        self.edge_scale = fs.readFloat()


class BoneWeightSDEF:
    def __init__(self, weight=0.0, c=None, r0=None, r1=None):
        self.weight = weight
        self.c = c
        self.r0 = r0
        self.r1 = r1


class BoneWeight:
    BDEF1 = 0
    BDEF2 = 1
    BDEF4 = 2
    SDEF = 3
    QDEF = 4

    def __init__(self):
        self.bones: list[int] = []
        self.weights = []
        self.type = self.BDEF1

    def load(self, fs: FileReadStream) -> None:
        self.type = fs.readByte()
        self.bones = []
        self.weights = []
        if self.type == self.BDEF1:
            self.bones.append(fs.readBoneIndex())
        elif self.type == self.BDEF2:
            self.bones.append(fs.readBoneIndex())
            self.bones.append(fs.readBoneIndex())
            self.weights.append(fs.readFloat())
        elif self.type in (self.BDEF4, self.QDEF):
            for _ in range(4):
                self.bones.append(fs.readBoneIndex())
            self.weights = fs.readVector(4)
        elif self.type == self.SDEF:
            self.bones.append(fs.readBoneIndex())
            self.bones.append(fs.readBoneIndex())
            sdef = BoneWeightSDEF()
            sdef.weight = fs.readFloat()
            sdef.c = fs.readVector(3)
            sdef.r0 = fs.readVector(3)
            sdef.r1 = fs.readVector(3)
            self.weights = sdef
        else:
            raise ValueError(f"Invalid PMX bone weight type: {self.type}")


class Texture:
    def __init__(self):
        self.path = ""

    def load(self, fs: FileReadStream) -> None:
        raw = fs.readStr().replace("\\", os.path.sep)
        if not os.path.isabs(raw):
            self.path = os.path.normpath(os.path.join(os.path.dirname(fs.path()), raw))
        else:
            self.path = raw


class Material:
    SPHERE_MODE_OFF = 0
    SPHERE_MODE_MULT = 1
    SPHERE_MODE_ADD = 2
    SPHERE_MODE_SUBTEX = 3

    def __init__(self):
        self.name = ""
        self.name_e = ""
        self.diffuse = (1.0, 1.0, 1.0, 1.0)
        self.specular = (0.0, 0.0, 0.0)
        self.shininess = 0.0
        self.ambient = (0.0, 0.0, 0.0)
        self.is_double_sided = True
        self.enabled_drop_shadow = True
        self.enabled_self_shadow_map = True
        self.enabled_self_shadow = True
        self.enabled_toon_edge = False
        self.edge_color = (0.0, 0.0, 0.0, 1.0)
        self.edge_size = 1.0
        self.texture = -1
        self.sphere_texture = -1
        self.sphere_texture_mode = 0
        self.is_shared_toon_texture = True
        self.toon_texture = 0
        self.comment = ""
        self.vertex_count = 0

    def load(self, fs: FileReadStream, num_textures: int) -> None:
        def _tex_idx(idx: int) -> int:
            return idx if 0 <= idx < num_textures else -1

        self.name = fs.readStr()
        self.name_e = fs.readStr()
        self.diffuse = fs.readVector(4)
        self.specular = fs.readVector(3)
        self.shininess = fs.readFloat()
        self.ambient = fs.readVector(3)

        flags = fs.readByte()
        self.is_double_sided = bool(flags & 1)
        self.enabled_drop_shadow = bool(flags & 2)
        self.enabled_self_shadow_map = bool(flags & 4)
        self.enabled_self_shadow = bool(flags & 8)
        self.enabled_toon_edge = bool(flags & 16)

        self.edge_color = fs.readVector(4)
        self.edge_size = fs.readFloat()

        self.texture = _tex_idx(fs.readTextureIndex())
        self.sphere_texture = _tex_idx(fs.readTextureIndex())
        self.sphere_texture_mode = fs.readSignedByte()

        self.is_shared_toon_texture = fs.readSignedByte() == 1
        if self.is_shared_toon_texture:
            self.toon_texture = fs.readSignedByte()
        else:
            self.toon_texture = _tex_idx(fs.readTextureIndex())

        self.comment = fs.readStr()
        self.vertex_count = fs.readCount()


class Bone:
    def __init__(self):
        self.name = ""
        self.name_e = ""
        self.location = (0.0, 0.0, 0.0)
        self.parent = -1
        self.transform_order = 0
        self.displayConnection = -1
        self.isRotatable = True
        self.isMovable = True
        self.visible = True
        self.isControllable = True
        self.isIK = False
        self.hasAdditionalRotate = False
        self.hasAdditionalLocation = False
        self.additionalTransform = None
        self.axis = None
        self.localCoordinate = None
        self.transAfterPhis = False
        self.externalTransKey = None
        self.target = None
        self.loopCount = 8
        self.rotationConstraint = 0.03
        self.ik_links: list[IKLink] = []

    def load(self, fs: FileReadStream) -> None:
        self.name = fs.readStr()
        self.name_e = fs.readStr()
        self.location = fs.readVector(3)
        self.parent = fs.readBoneIndex()
        self.transform_order = fs.readInt()

        flags = fs.readShort()
        if flags & 0x0001:
            self.displayConnection = fs.readBoneIndex()
        else:
            self.displayConnection = fs.readVector(3)

        self.isRotatable = (flags & 0x0002) != 0
        self.isMovable = (flags & 0x0004) != 0
        self.visible = (flags & 0x0008) != 0
        self.isControllable = (flags & 0x0010) != 0
        self.isIK = (flags & 0x0020) != 0

        self.hasAdditionalRotate = (flags & 0x0100) != 0
        self.hasAdditionalLocation = (flags & 0x0200) != 0
        if self.hasAdditionalRotate or self.hasAdditionalLocation:
            self.additionalTransform = (fs.readBoneIndex(), fs.readFloat())
        else:
            self.additionalTransform = None

        self.axis = fs.readVector(3) if (flags & 0x0400) else None
        if flags & 0x0800:
            self.localCoordinate = Coordinate(fs.readVector(3), fs.readVector(3))
        else:
            self.localCoordinate = None

        self.transAfterPhis = (flags & 0x1000) != 0
        self.externalTransKey = fs.readInt() if (flags & 0x2000) else None

        if self.isIK:
            self.target = fs.readBoneIndex()
            self.loopCount = fs.readInt()
            self.rotationConstraint = fs.readFloat()
            iklink_num = fs.readCount()
            self.ik_links = []
            for _ in range(iklink_num):
                link = IKLink()
                link.load(fs)
                self.ik_links.append(link)


class IKLink:
    def __init__(self):
        self.target = -1
        self.maximumAngle = None
        self.minimumAngle = None

    def load(self, fs: FileReadStream) -> None:
        self.target = fs.readBoneIndex()
        if fs.readByte() == 1:
            self.minimumAngle = fs.readVector(3)
            self.maximumAngle = fs.readVector(3)
        else:
            self.minimumAngle = None
            self.maximumAngle = None


class Morph:
    CATEGORY_SYSTEM = 0
    CATEGORY_EYEBROW = 1
    CATEGORY_EYE = 2
    CATEGORY_MOUTH = 3
    CATEGORY_OTHER = 4

    def __init__(self, name: str, name_e: str, category: int, **kwargs):
        self.offsets = []
        self.name = name
        self.name_e = name_e
        self.category = category

    def type_index(self) -> int:
        raise NotImplementedError

    @staticmethod
    def create(fs: FileReadStream) -> Morph:
        _CLASSES = {
            0: GroupMorph,
            1: VertexMorph,
            2: BoneMorph,
            3: UVMorph,
            4: UVMorph,
            5: UVMorph,
            6: UVMorph,
            7: UVMorph,
            8: MaterialMorph,
        }
        name = fs.readStr()
        name_e = fs.readStr()
        category = fs.readSignedByte()
        type_index = fs.readSignedByte()
        ret = _CLASSES[type_index](name, name_e, category, type_index=type_index)
        ret.load(fs)
        return ret

    def load(self, fs: FileReadStream) -> None:
        raise NotImplementedError


class VertexMorph(Morph):
    def type_index(self) -> int:
        return 1

    def load(self, fs: FileReadStream) -> None:
        num = fs.readCount()
        self.offsets = []
        for _ in range(num):
            t = VertexMorphOffset()
            t.load(fs)
            self.offsets.append(t)


class VertexMorphOffset:
    def __init__(self):
        self.index = 0
        self.offset = (0.0, 0.0, 0.0)

    def load(self, fs: FileReadStream) -> None:
        self.index = fs.readVertexIndex()
        self.offset = fs.readVector(3)


class UVMorph(Morph):
    def __init__(self, *args, **kwargs):
        self.uv_index = kwargs.get("type_index", 3) - 3
        super().__init__(*args, **kwargs)

    def type_index(self) -> int:
        return self.uv_index + 3

    def load(self, fs: FileReadStream) -> None:
        num = fs.readCount()
        self.offsets = []
        for _ in range(num):
            t = UVMorphOffset()
            t.load(fs)
            self.offsets.append(t)


class UVMorphOffset:
    def __init__(self):
        self.index = 0
        self.offset = (0.0, 0.0, 0.0, 0.0)

    def load(self, fs: FileReadStream) -> None:
        self.index = fs.readVertexIndex()
        self.offset = fs.readVector(4)


class BoneMorph(Morph):
    def type_index(self) -> int:
        return 2

    def load(self, fs: FileReadStream) -> None:
        num = fs.readCount()
        self.offsets = []
        for _ in range(num):
            t = BoneMorphOffset()
            t.load(fs)
            self.offsets.append(t)


class BoneMorphOffset:
    def __init__(self):
        self.index = -1
        self.location_offset = (0.0, 0.0, 0.0)
        self.rotation_offset = (0.0, 0.0, 0.0, 1.0)

    def load(self, fs: FileReadStream) -> None:
        self.index = fs.readBoneIndex()
        self.location_offset = fs.readVector(3)
        self.rotation_offset = fs.readVector(4)
        if not any(self.rotation_offset):
            self.rotation_offset = (0.0, 0.0, 0.0, 1.0)


class MaterialMorph(Morph):
    def type_index(self) -> int:
        return 8

    def load(self, fs: FileReadStream) -> None:
        num = fs.readCount()
        self.offsets = []
        for _ in range(num):
            t = MaterialMorphOffset()
            t.load(fs)
            self.offsets.append(t)


class MaterialMorphOffset:
    TYPE_MULT = 0
    TYPE_ADD = 1

    def __init__(self):
        self.index = 0
        self.offset_type = 0
        self.diffuse_offset = (0.0, 0.0, 0.0, 0.0)
        self.specular_offset = (0.0, 0.0, 0.0)
        self.shininess_offset = 0.0
        self.ambient_offset = (0.0, 0.0, 0.0)
        self.edge_color_offset = (0.0, 0.0, 0.0, 0.0)
        self.edge_size_offset = 0.0
        self.texture_factor = (0.0, 0.0, 0.0, 0.0)
        self.sphere_texture_factor = (0.0, 0.0, 0.0, 0.0)
        self.toon_texture_factor = (0.0, 0.0, 0.0, 0.0)

    def load(self, fs: FileReadStream) -> None:
        self.index = fs.readMaterialIndex()
        self.offset_type = fs.readSignedByte()
        self.diffuse_offset = fs.readVector(4)
        self.specular_offset = fs.readVector(3)
        self.shininess_offset = fs.readFloat()
        self.ambient_offset = fs.readVector(3)
        self.edge_color_offset = fs.readVector(4)
        self.edge_size_offset = fs.readFloat()
        self.texture_factor = fs.readVector(4)
        self.sphere_texture_factor = fs.readVector(4)
        self.toon_texture_factor = fs.readVector(4)


class GroupMorph(Morph):
    def type_index(self) -> int:
        return 0

    def load(self, fs: FileReadStream) -> None:
        num = fs.readCount()
        self.offsets = []
        for _ in range(num):
            t = GroupMorphOffset()
            t.load(fs)
            self.offsets.append(t)


class GroupMorphOffset:
    def __init__(self):
        self.morph = -1
        self.factor = 0.0

    def load(self, fs: FileReadStream) -> None:
        self.morph = fs.readMorphIndex()
        self.factor = fs.readFloat()


class Display:
    def __init__(self):
        self.name = ""
        self.name_e = ""
        self.isSpecial = False
        self.data: list[tuple[int, int]] = []

    def load(self, fs: FileReadStream) -> None:
        self.name = fs.readStr()
        self.name_e = fs.readStr()
        self.isSpecial = fs.readByte() == 1
        num = fs.readCount()
        self.data = []
        for _ in range(num):
            disp_type = fs.readByte()
            if disp_type == 0:
                self.data.append((disp_type, fs.readBoneIndex()))
            elif disp_type == 1:
                self.data.append((disp_type, fs.readMorphIndex()))
            else:
                raise InvalidFileError(f"Invalid display item type: {disp_type}")


class Rigid:
    TYPE_SPHERE = 0
    TYPE_BOX = 1
    TYPE_CAPSULE = 2

    MODE_STATIC = 0
    MODE_DYNAMIC = 1
    MODE_DYNAMIC_BONE = 2

    def __init__(self):
        self.name = ""
        self.name_e = ""
        self.bone: int | None = None
        self.collision_group_number = 0
        self.collision_group_mask = 0
        self.type = 0
        self.size = (0.0, 0.0, 0.0)
        self.location = (0.0, 0.0, 0.0)
        self.rotation = (0.0, 0.0, 0.0)
        self.mass = 1.0
        self.velocity_attenuation = 0.0
        self.rotation_attenuation = 0.0
        self.bounce = 0.0
        self.friction = 0.0
        self.mode = 0

    def load(self, fs: FileReadStream) -> None:
        self.name = fs.readStr()
        self.name_e = fs.readStr()
        bone_idx = fs.readBoneIndex()
        self.bone = bone_idx if bone_idx >= 0 else None
        self.collision_group_number = fs.readSignedByte()
        self.collision_group_mask = fs.readUnsignedShort()
        self.type = fs.readSignedByte()
        self.size = fs.readVector(3)
        self.location = fs.readVector(3)
        self.rotation = fs.readVector(3)
        self.mass = fs.readFloat()
        self.velocity_attenuation = fs.readFloat()
        self.rotation_attenuation = fs.readFloat()
        self.bounce = fs.readFloat()
        self.friction = fs.readFloat()
        self.mode = fs.readSignedByte()


class Joint:
    MODE_SPRING6DOF = 0

    def __init__(self):
        self.name = ""
        self.name_e = ""
        self.mode = 0
        self.src_rigid: int | None = None
        self.dest_rigid: int | None = None
        self.location = (0.0, 0.0, 0.0)
        self.rotation = (0.0, 0.0, 0.0)
        self.minimum_location = (0.0, 0.0, 0.0)
        self.maximum_location = (0.0, 0.0, 0.0)
        self.minimum_rotation = (0.0, 0.0, 0.0)
        self.maximum_rotation = (0.0, 0.0, 0.0)
        self.spring_constant = (0.0, 0.0, 0.0)
        self.spring_rotation_constant = (0.0, 0.0, 0.0)

    def load(self, fs: FileReadStream) -> None:
        try:
            self._load(fs)
        except (struct.error, InvalidFileError):
            if self.src_rigid is None or self.dest_rigid is None:
                raise
            self.location = self.location or (0.0, 0.0, 0.0)
            self.rotation = self.rotation or (0.0, 0.0, 0.0)
            self.minimum_location = self.minimum_location or (0.0, 0.0, 0.0)
            self.maximum_location = self.maximum_location or (0.0, 0.0, 0.0)
            self.minimum_rotation = self.minimum_rotation or (0.0, 0.0, 0.0)
            self.maximum_rotation = self.maximum_rotation or (0.0, 0.0, 0.0)
            self.spring_constant = self.spring_constant or (0.0, 0.0, 0.0)
            self.spring_rotation_constant = self.spring_rotation_constant or (0.0, 0.0, 0.0)

    def _load(self, fs: FileReadStream) -> None:
        self.name = fs.readStr()
        self.name_e = fs.readStr()
        self.mode = fs.readSignedByte()
        src = fs.readRigidIndex()
        dst = fs.readRigidIndex()
        self.src_rigid = src if src >= 0 else None
        self.dest_rigid = dst if dst >= 0 else None
        self.location = fs.readVector(3)
        self.rotation = fs.readVector(3)
        self.minimum_location = fs.readVector(3)
        self.maximum_location = fs.readVector(3)
        self.minimum_rotation = fs.readVector(3)
        self.maximum_rotation = fs.readVector(3)
        self.spring_constant = fs.readVector(3)
        self.spring_rotation_constant = fs.readVector(3)


def load(path: str) -> Model:
    with FileReadStream(path) as fs:
        header = Header()
        header.load(fs)
        fs.setHeader(header)
        model = Model()
        try:
            model.load(fs)
        except struct.error:
            logging.exception("Corrupted PMX file: %s", path)
        return model
