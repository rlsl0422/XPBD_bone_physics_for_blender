"""Pure-Python read-only PMD 1.0 parser (no bpy or mathutils dependency)."""

from __future__ import annotations

import collections
import logging
import os
import re
import struct


class InvalidFileError(Exception):
    pass


class FileReadStream:
    def __init__(self, path: str):
        self.__path = path
        self.__fin = open(path, "rb")

    def __enter__(self) -> FileReadStream:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def path(self) -> str:
        return self.__path

    def close(self) -> None:
        if self.__fin is not None:
            self.__fin.close()
            self.__fin = None

    def readInt(self) -> int:
        (v,) = struct.unpack("<i", self.__fin.read(4))
        return v

    def readUnsignedInt(self) -> int:
        (v,) = struct.unpack("<I", self.__fin.read(4))
        return v

    def readShort(self) -> int:
        (v,) = struct.unpack("<h", self.__fin.read(2))
        return v

    def readUnsignedShort(self) -> int:
        (v,) = struct.unpack("<H", self.__fin.read(2))
        return v

    def readStr(self, size: int) -> str:
        buf = self.__fin.read(size)
        if not buf or buf[0] == 0xFD:
            return ""
        return buf.split(b"\x00")[0].decode("cp932", errors="replace")

    def readFloat(self) -> float:
        (v,) = struct.unpack("<f", self.__fin.read(4))
        return v

    def readVector(self, size: int) -> tuple[float, ...]:
        return struct.unpack("<" + "f" * size, self.__fin.read(4 * size))

    def readByte(self) -> int:
        (v,) = struct.unpack("<B", self.__fin.read(1))
        return v

    def readBytes(self, length: int) -> bytes:
        return self.__fin.read(length)

    def readSignedByte(self) -> int:
        (v,) = struct.unpack("<b", self.__fin.read(1))
        return v


class Header:
    PMD_SIGN = b"Pmd"
    VERSION = 1.0

    def __init__(self):
        self.sign = self.PMD_SIGN
        self.version = self.VERSION
        self.model_name = ""
        self.comment = ""

    def load(self, fs: FileReadStream) -> None:
        sign = fs.readBytes(3)
        if sign != self.PMD_SIGN:
            raise InvalidFileError("Not a PMD file")
        version = fs.readFloat()
        if abs(version - self.version) > 1e-4:
            raise InvalidFileError(f"Unsupported PMD version: {version}")
        self.model_name = fs.readStr(20)
        self.comment = fs.readStr(256)


class Vertex:
    def __init__(self):
        self.position = (0.0, 0.0, 0.0)
        self.normal = (1.0, 0.0, 0.0)
        self.uv = (0.0, 0.0)
        self.bones = [-1, -1]
        self.weight = 0
        self.enable_edge = 0

    def load(self, fs: FileReadStream) -> None:
        self.position = fs.readVector(3)
        self.normal = fs.readVector(3)
        self.uv = fs.readVector(2)
        self.bones = [fs.readUnsignedShort(), fs.readUnsignedShort()]
        self.weight = fs.readByte()
        self.enable_edge = fs.readByte()


class Material:
    def __init__(self):
        self.diffuse = (1.0, 1.0, 1.0, 1.0)
        self.shininess = 0.0
        self.specular = (0.0, 0.0, 0.0)
        self.ambient = (0.0, 0.0, 0.0)
        self.toon_index = 0
        self.edge_flag = 0
        self.vertex_count = 0
        self.texture_path = ""
        self.sphere_path = ""
        self.sphere_mode = 1

    def load(self, fs: FileReadStream) -> None:
        self.diffuse = fs.readVector(4)
        self.shininess = fs.readFloat()
        self.specular = fs.readVector(3)
        self.ambient = fs.readVector(3)
        self.toon_index = fs.readSignedByte()
        self.edge_flag = fs.readByte()
        self.vertex_count = fs.readUnsignedInt()
        tex_path = fs.readStr(20).replace("\\", os.path.sep)
        parts = tex_path.split("*")
        if parts and not re.search(r"\.sp([ha])$", parts[0], flags=re.IGNORECASE):
            self.texture_path = parts.pop(0)
        if parts:
            self.sphere_path = parts.pop(0)
            if self.sphere_path and self.sphere_path[-1] in "aA":
                self.sphere_mode = 2


class Bone:
    def __init__(self):
        self.name = ""
        self.name_e = ""
        self.parent = -1
        self.tail_bone = -1
        self.type = 1
        self.ik_bone = 0
        self.position = (0.0, 0.0, 0.0)

    def load(self, fs: FileReadStream) -> None:
        self.name = fs.readStr(20)
        parent = fs.readUnsignedShort()
        self.parent = -1 if parent == 0xFFFF else parent
        tail = fs.readUnsignedShort()
        self.tail_bone = -1 if tail == 0xFFFF else tail
        self.type = fs.readByte()
        self.ik_bone = fs.readShort() if self.type == 9 else fs.readUnsignedShort()
        self.position = fs.readVector(3)


class IK:
    def __init__(self):
        self.bone = 0
        self.target_bone = 0
        self.ik_chain = 0
        self.iterations = 0
        self.control_weight = 0.0
        self.ik_child_bones: list[int] = []

    def load(self, fs: FileReadStream) -> None:
        self.bone = fs.readUnsignedShort()
        self.target_bone = fs.readUnsignedShort()
        self.ik_chain = fs.readByte()
        self.iterations = fs.readUnsignedShort()
        self.control_weight = fs.readFloat()
        self.ik_child_bones = [fs.readUnsignedShort() for _ in range(self.ik_chain)]


class MorphData:
    def __init__(self):
        self.index = 0
        self.offset = (0.0, 0.0, 0.0)

    def load(self, fs: FileReadStream) -> None:
        self.index = fs.readUnsignedInt()
        self.offset = fs.readVector(3)


class VertexMorph:
    def __init__(self):
        self.name = ""
        self.name_e = ""
        self.type = 0
        self.data: list[MorphData] = []

    def load(self, fs: FileReadStream) -> None:
        self.name = fs.readStr(20)
        data_size = fs.readUnsignedInt()
        self.type = fs.readByte()
        self.data = []
        for _ in range(data_size):
            t = MorphData()
            t.load(fs)
            self.data.append(t)


class RigidBody:
    def __init__(self):
        self.name = ""
        self.bone = -1
        self.collision_group_number = 0
        self.collision_group_mask = 0
        self.type = 0
        self.size = (0.0, 0.0, 0.0)
        self.location = (0.0, 0.0, 0.0)
        self.rotation = (0.0, 0.0, 0.0)
        self.mass = 0.0
        self.velocity_attenuation = 0.0
        self.rotation_attenuation = 0.0
        self.friction = 0.0
        self.bounce = 0.0
        self.mode = 0

    def load(self, fs: FileReadStream) -> None:
        self.name = fs.readStr(20)
        bone = fs.readUnsignedShort()
        self.bone = -1 if bone == 0xFFFF else bone
        self.collision_group_number = fs.readByte()
        self.collision_group_mask = fs.readUnsignedShort()
        self.type = fs.readByte()
        self.size = fs.readVector(3)
        self.location = fs.readVector(3)
        self.rotation = fs.readVector(3)
        self.mass = fs.readFloat()
        self.velocity_attenuation = fs.readFloat()
        self.rotation_attenuation = fs.readFloat()
        self.bounce = fs.readFloat()
        self.friction = fs.readFloat()
        self.mode = fs.readByte()


class Joint:
    def __init__(self):
        self.name = ""
        self.src_rigid = 0
        self.dest_rigid = 0
        self.location = (0.0, 0.0, 0.0)
        self.rotation = (0.0, 0.0, 0.0)
        self.minimum_location = (0.0, 0.0, 0.0)
        self.maximum_location = (0.0, 0.0, 0.0)
        self.minimum_rotation = (0.0, 0.0, 0.0)
        self.maximum_rotation = (0.0, 0.0, 0.0)
        self.spring_constant = (0.0, 0.0, 0.0)
        self.spring_rotation_constant = (0.0, 0.0, 0.0)

    def load(self, fs: FileReadStream) -> None:
        self.name = fs.readStr(20)
        self.src_rigid = fs.readUnsignedInt()
        self.dest_rigid = fs.readUnsignedInt()
        self.location = fs.readVector(3)
        self.rotation = fs.readVector(3)
        self.minimum_location = fs.readVector(3)
        self.maximum_location = fs.readVector(3)
        self.minimum_rotation = fs.readVector(3)
        self.maximum_rotation = fs.readVector(3)
        self.spring_constant = fs.readVector(3)
        self.spring_rotation_constant = fs.readVector(3)


class Model:
    def __init__(self):
        self.vertices: list[Vertex] = []
        self.faces: list[tuple[int, int, int]] = []
        self.materials: list[Material] = []
        self.bones: list[Bone] = []
        self.iks: list[IK] = []
        self.morphs: list[VertexMorph] = []
        self.facial_disp_morphs: list[int] = []
        self.bone_disp_names: list = []
        self.bone_disp_lists: dict = collections.OrderedDict()
        self.name = ""
        self.comment = ""
        self.name_e = ""
        self.comment_e = ""
        self.toon_textures: list[str] = []
        self.rigid_bodies: list[RigidBody] = []
        self.joints: list[Joint] = []

    def load(self, fs: FileReadStream) -> None:
        header = Header()
        header.load(fs)
        self.name = header.model_name
        self.comment = header.comment

        vert_count = fs.readUnsignedInt()
        self.vertices = []
        for _ in range(vert_count):
            v = Vertex()
            v.load(fs)
            self.vertices.append(v)

        face_vert_count = fs.readUnsignedInt()
        self.faces = []
        for _ in range(face_vert_count // 3):
            f1 = fs.readUnsignedShort()
            f2 = fs.readUnsignedShort()
            f3 = fs.readUnsignedShort()
            self.faces.append((f3, f2, f1))

        mat_count = fs.readUnsignedInt()
        self.materials = []
        for _ in range(mat_count):
            m = Material()
            m.load(fs)
            self.materials.append(m)

        bone_count = fs.readUnsignedShort()
        self.bones = []
        for _ in range(bone_count):
            b = Bone()
            b.load(fs)
            self.bones.append(b)

        ik_count = fs.readUnsignedShort()
        self.iks = []
        for _ in range(ik_count):
            ik = IK()
            ik.load(fs)
            self.iks.append(ik)

        morph_count = fs.readUnsignedShort()
        self.morphs = []
        for _ in range(morph_count):
            mp = VertexMorph()
            mp.load(fs)
            self.morphs.append(mp)

        self.facial_disp_morphs = [fs.readUnsignedShort() for _ in range(fs.readByte())]

        self.bone_disp_lists = collections.OrderedDict()
        bone_disps = []
        for _ in range(fs.readByte()):
            name = fs.readStr(50)
            self.bone_disp_lists[name] = []
            bone_disps.append(name)
        self.bone_disp_names = [bone_disps, None]

        for _ in range(fs.readUnsignedInt()):
            bone_index = fs.readUnsignedShort()
            disp_index = fs.readByte()
            if 1 <= disp_index <= len(bone_disps):
                self.bone_disp_lists[bone_disps[disp_index - 1]].append(bone_index)

        try:
            eng_flag = fs.readByte()
        except struct.error:
            return

        if eng_flag:
            self.name_e = fs.readStr(20)
            self.comment_e = fs.readStr(256)
            for b in self.bones:
                b.name_e = fs.readStr(20)
            for i in range(1, len(self.morphs)):
                self.morphs[i].name_e = fs.readStr(20)
            self.bone_disp_names[1] = [fs.readStr(50) for _ in bone_disps]

        try:
            self.toon_textures = [fs.readStr(100).replace("\\", os.path.sep) for _ in range(10)]
        except struct.error:
            return

        try:
            rigid_count = fs.readUnsignedInt()
        except struct.error:
            return

        self.rigid_bodies = []
        for _ in range(rigid_count):
            r = RigidBody()
            r.load(fs)
            self.rigid_bodies.append(r)

        try:
            joint_count = fs.readUnsignedInt()
        except struct.error:
            return

        self.joints = []
        for _ in range(joint_count):
            j = Joint()
            j.load(fs)
            self.joints.append(j)


def load(path: str) -> Model:
    with FileReadStream(path) as fs:
        model = Model()
        try:
            model.load(fs)
        except struct.error:
            logging.exception("Corrupted PMD file: %s", path)
        return model
