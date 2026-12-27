"""Unified Global XPBD Solver Coordinator & Cross-Addon Runtime Registry.

Provides a per-Armature / per-Scene XpbdGlobalWorld (C-API v8) that binds:
- xpbd_bone_physics rigid-body bone chains (BONE_PHYSICS)
- Experimental topology-adaptive cloth meshes (CLOTH)
- Derived addons such as xpbd_anim_assist FBIK / AutoPhysics (FBIK_BODY)
- Any future derived XPBD domain plugins (CUSTOM)

Derived addons discover this hub dynamically via:
    bpy.app.driver_namespace.get("__xpbd_global_solver__")
with zero hard module imports, keeping standalone addons 100% independent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import sys
import types
from typing import Any, Dict, Optional

import bpy

from .xpbd_bridge import (
    GlobalDomainKind,
    XpbdGlobalClothAttachDesc,
    XpbdGlobalRigidAttachDesc,
    XpbdGlobalWorld,
    XpbdGlobalWorldCouplingConfig,
    XpbdGlobalWorldForces,
    has_fbik_api,
    has_global_world_api,
    load_xpbd_capi,
)


GLOBAL_SOLVER_NAMESPACE_KEY = "__xpbd_global_solver__"

_KIND_NAME_MAP = {
    "BONE_PHYSICS": int(GlobalDomainKind.BONE_PHYSICS),
    "FBIK_BODY": int(GlobalDomainKind.FBIK_BODY),
    "CLOTH": int(GlobalDomainKind.CLOTH),
    "CUSTOM": int(GlobalDomainKind.CUSTOM),
}


def _resolve_domain_kind(kind: Any) -> int:
    if isinstance(kind, int):
        return int(kind)
    return _KIND_NAME_MAP.get(str(kind).upper(), int(GlobalDomainKind.CUSTOM))


@dataclass
class _ExternalRigidMeta:
    handle_key: int
    raw_handle: Any
    domain_id: int
    kind: int
    auto_export_bone: bool = False
    auto_export_cloth: bool = False
    desc: XpbdGlobalRigidAttachDesc = field(default_factory=XpbdGlobalRigidAttachDesc)


class ManagedGlobalWorld:
    """Wrapper around one native XpbdGlobalWorld bound to an Armature or standalone owner."""

    def __init__(self, owner_uid: int, lib_path: Optional[str] = None) -> None:
        self.owner_uid: int = int(owner_uid)
        self.lib_path: Optional[str] = lib_path
        self.world: Optional[XpbdGlobalWorld] = (
            XpbdGlobalWorld(lib_path=lib_path) if has_global_world_api(lib_path) else None
        )
        self.primary_rigid_handle_key: int = 0
        self.primary_rigid_domain_id: int = -1
        self.primary_rigid_desc: Optional[XpbdGlobalRigidAttachDesc] = None

        # Cloth domains owned by xpbd_bone_physics: mesh_uid -> (handle_key, domain_id, desc)
        self.cloth_domains: Dict[int, tuple] = {}
        # External rigid domains attached by derived addons (e.g., xpbd_anim_assist FBIK_BODY)
        self.external_rigids: Dict[int, _ExternalRigidMeta] = {}
        # External cloth domains attached by derived addons: handle_key -> (raw_handle, domain_id, desc)
        self.external_cloths: Dict[int, tuple] = {}

        self.last_stats_dict: Dict[str, Any] = {}

    @property
    def available(self) -> bool:
        return self.world is not None

    def close(self) -> None:
        if self.world is not None:
            self.world.close()
            self.world = None
        self.primary_rigid_handle_key = 0
        self.primary_rigid_domain_id = -1
        self.cloth_domains.clear()
        self.external_rigids.clear()
        self.external_cloths.clear()

    def clear_domains(self) -> None:
        if self.world is not None:
            self.world.clear()
        self.primary_rigid_handle_key = 0
        self.primary_rigid_domain_id = -1
        self.cloth_domains.clear()
        self.external_rigids.clear()
        self.external_cloths.clear()

    @staticmethod
    def _handle_key(obj) -> int:
        raw = getattr(obj, "_handle", obj)
        if raw is None:
            return 0
        val = getattr(raw, "value", raw)
        try:
            return int(val)
        except Exception:
            return id(raw)

    def configure_coupling(
        self,
        *,
        lockstep_substeps: Optional[int] = None,
        enable_shared_colliders: Optional[bool] = None,
        enable_global_forces: Optional[bool] = None,
        enable_body_to_cloth: Optional[bool] = None,
        enable_cloth_to_body: Optional[bool] = None,
        cloth_to_body_strength: Optional[float] = None,
        enable_fbik_to_bone_colliders: Optional[bool] = None,
        fbik_collider_layer: Optional[int] = None,
    ) -> bool:
        if self.world is None:
            return False
        cfg = self.world.get_coupling_config()
        if lockstep_substeps is not None:
            cfg.lockstep_substeps = max(1, min(16, int(lockstep_substeps)))
        if enable_shared_colliders is not None:
            cfg.enable_shared_colliders = 1 if enable_shared_colliders else 0
        if enable_global_forces is not None:
            cfg.enable_global_forces = 1 if enable_global_forces else 0
        if enable_body_to_cloth is not None:
            cfg.enable_body_to_cloth = 1 if enable_body_to_cloth else 0
        if enable_cloth_to_body is not None:
            cfg.enable_cloth_to_body = 1 if enable_cloth_to_body else 0
        if cloth_to_body_strength is not None:
            cfg.cloth_to_body_strength = max(0.0, min(1.0, float(cloth_to_body_strength)))
        if enable_fbik_to_bone_colliders is not None:
            cfg.enable_fbik_to_bone_colliders = 1 if enable_fbik_to_bone_colliders else 0
        if fbik_collider_layer is not None:
            cfg.fbik_collider_layer = int(fbik_collider_layer)
        self.world.set_coupling_config(cfg)
        return True

    def sync_global_forces(self, sim_pg) -> None:
        if self.world is None or sim_pg is None:
            return
        gf = XpbdGlobalWorldForces()
        g = sim_pg.gravity
        w = sim_pg.wind_direction
        gf.gravity[0], gf.gravity[1], gf.gravity[2] = float(g[0]), float(g[1]), float(g[2])
        gf.wind_direction[0], gf.wind_direction[1], gf.wind_direction[2] = float(w[0]), float(w[1]), float(w[2])
        gf.wind_strength = float(getattr(sim_pg, "wind_strength", 0.0))
        gf.wind_turbulence = float(getattr(sim_pg, "wind_turbulence", 0.0))
        gf.wind_frequency = float(getattr(sim_pg, "wind_frequency", 1.5))
        self.world.set_global_forces(gf)

    def sync_shared_colliders(self, colliders_arr, count: int) -> None:
        if self.world is None:
            return
        n = int(count) if colliders_arr is not None else 0
        self.world.set_shared_colliders_array(colliders_arr, n)

        # Auto-adjust FBIK collider export when caller left export flags to auto:
        # Count ONLY bone-attached body colliders (not world/scene PLANE or OBJECT obstacles)
        # so adding a floor plane never silently disables FBIK body capsule export!
        has_manual_bone_cols = False
        owner_arm = next(
            (o for o in bpy.data.objects if o.type == "ARMATURE" and int(o.session_uid) == self.owner_uid),
            None,
        )
        if owner_arm is not None and hasattr(owner_arm, "xpbd_bone_physics"):
            try:
                bp_cols = getattr(owner_arm.xpbd_bone_physics, "colliders", ())
                has_manual_bone_cols = any(
                    bool(getattr(c, "enabled", True))
                    and getattr(c, "attach_mode", "BONE") == "BONE"
                    and getattr(c, "shape_type", "") != "PLANE"
                    and bool(getattr(c, "bone_name", ""))
                    for c in bp_cols
                )
            except Exception:
                has_manual_bone_cols = False
        want_export = 0 if has_manual_bone_cols else 1
        for meta in self.external_rigids.values():
            if not meta.auto_export_bone and not meta.auto_export_cloth:
                continue
            changed = False
            if meta.auto_export_bone:
                if meta.desc.export_colliders_to_bone != want_export:
                    meta.desc.export_colliders_to_bone = want_export
                    changed = True
            if meta.auto_export_cloth:
                if meta.desc.export_colliders_to_cloth != want_export:
                    meta.desc.export_colliders_to_cloth = want_export
                    changed = True
            if changed:
                self.world.update_rigid_domain(meta.domain_id, meta.desc)

    def ensure_primary_rigid(
        self,
        solver,
        *,
        enabled: bool = True,
        step_in_world: bool = True,
        export_colliders_to_cloth: bool = False,
        receive_shared_colliders: bool = True,
        collider_radius_scale: float = 1.0,
    ) -> int:
        if self.world is None or solver is None:
            return -1
        hkey = self._handle_key(solver)
        if hkey == 0:
            return -1
        desc = self.world.default_rigid_attach_desc()
        desc.kind = int(GlobalDomainKind.BONE_PHYSICS)
        desc.enabled = 1 if enabled else 0
        desc.step_in_world = 1 if step_in_world else 0
        desc.export_colliders_to_cloth = 1 if export_colliders_to_cloth else 0
        desc.export_colliders_to_bone = 0
        desc.export_collider_layer = 1
        desc.export_dynamic_only = 1
        desc.collider_radius_scale = float(collider_radius_scale)
        desc.receive_shared_colliders = 1 if receive_shared_colliders else 0
        desc.receive_global_forces = 0

        if hkey != self.primary_rigid_handle_key or self.primary_rigid_domain_id < 0:
            self.primary_rigid_domain_id = self.world.attach_rigid_solver(solver, desc)
            self.primary_rigid_handle_key = hkey
        else:
            self.world.update_rigid_domain(self.primary_rigid_domain_id, desc)
        self.primary_rigid_desc = desc
        return self.primary_rigid_domain_id

    def detach_primary_rigid(self, solver) -> None:
        if self.world is not None and solver is not None:
            self.world.detach_rigid_solver(solver)
        self.primary_rigid_handle_key = 0
        self.primary_rigid_domain_id = -1

    def ensure_cloth(
        self,
        mesh_uid: int,
        cloth_solver,
        *,
        enabled: bool = True,
        step_in_world: bool = True,
        receive_shared_colliders: bool = True,
        receive_body_colliders: bool = True,
        feedback_to_bodies: bool = False,
        feedback_strength: float = 0.25,
    ) -> int:
        if self.world is None or cloth_solver is None:
            return -1
        hkey = self._handle_key(cloth_solver)
        if hkey == 0:
            return -1
        desc = self.world.default_cloth_attach_desc()
        desc.enabled = 1 if enabled else 0
        desc.step_in_world = 1 if step_in_world else 0
        desc.receive_shared_colliders = 1 if receive_shared_colliders else 0
        desc.receive_body_colliders = 1 if receive_body_colliders else 0
        desc.receive_global_forces = 0
        desc.feedback_to_bodies = 1 if feedback_to_bodies else 0
        desc.feedback_strength = float(feedback_strength)

        prev = self.cloth_domains.get(mesh_uid)
        if prev is None or prev[0] != hkey or prev[1] < 0:
            dom_id = self.world.attach_cloth_solver(cloth_solver, desc)
            self.cloth_domains[mesh_uid] = (hkey, dom_id, desc)
            return dom_id
        self.world.update_cloth_domain(prev[1], desc)
        self.cloth_domains[mesh_uid] = (hkey, prev[1], desc)
        return prev[1]

    def detach_cloth(self, mesh_uid: int, cloth_solver=None) -> None:
        if self.world is not None and cloth_solver is not None:
            self.world.detach_cloth_solver(cloth_solver)
        self.cloth_domains.pop(mesh_uid, None)

    def attach_external_rigid(
        self,
        solver_or_handle,
        *,
        kind: Any = GlobalDomainKind.FBIK_BODY,
        enabled: bool = True,
        step_in_world: bool = False,
        export_colliders_to_bone: Optional[bool] = None,
        export_colliders_to_cloth: Optional[bool] = None,
        export_collider_layer: int = 1,
        export_dynamic_only: bool = False,
        collider_radius_scale: float = 1.0,
        receive_shared_colliders: bool = True,
        receive_global_forces: bool = False,
    ) -> int:
        if self.world is None or solver_or_handle is None:
            return -1
        hkey = self._handle_key(solver_or_handle)
        if hkey == 0:
            return -1
        desc = self.world.default_rigid_attach_desc()
        desc.kind = _resolve_domain_kind(kind)
        desc.enabled = 1 if enabled else 0
        desc.step_in_world = 1 if step_in_world else 0
        desc.export_colliders_to_bone = 1 if (export_colliders_to_bone is True) else 0
        desc.export_colliders_to_cloth = 1 if (export_colliders_to_cloth is True) else 0
        desc.export_collider_layer = int(export_collider_layer)
        desc.export_dynamic_only = 1 if export_dynamic_only else 0
        desc.collider_radius_scale = float(collider_radius_scale)
        desc.receive_shared_colliders = 1 if receive_shared_colliders else 0
        desc.receive_global_forces = 1 if receive_global_forces else 0

        dom_id = self.world.attach_rigid_solver(solver_or_handle, desc)
        if dom_id >= 0:
            self.external_rigids[hkey] = _ExternalRigidMeta(
                handle_key=hkey,
                raw_handle=solver_or_handle,
                domain_id=dom_id,
                kind=desc.kind,
                auto_export_bone=(export_colliders_to_bone is None),
                auto_export_cloth=(export_colliders_to_cloth is None),
                desc=desc,
            )
        return dom_id

    def detach_external_rigid(self, solver_or_handle) -> bool:
        if self.world is None or solver_or_handle is None:
            return False
        hkey = self._handle_key(solver_or_handle)
        ok = self.world.detach_rigid_solver(solver_or_handle)
        self.external_rigids.pop(hkey, None)
        return ok

    def attach_external_cloth(
        self,
        cloth_or_handle,
        *,
        enabled: bool = True,
        step_in_world: bool = True,
        receive_shared_colliders: bool = True,
        receive_body_colliders: bool = True,
        receive_global_forces: bool = False,
        feedback_to_bodies: bool = False,
        feedback_strength: float = 0.25,
    ) -> int:
        if self.world is None or cloth_or_handle is None:
            return -1
        hkey = self._handle_key(cloth_or_handle)
        if hkey == 0:
            return -1
        desc = self.world.default_cloth_attach_desc()
        desc.enabled = 1 if enabled else 0
        desc.step_in_world = 1 if step_in_world else 0
        desc.receive_shared_colliders = 1 if receive_shared_colliders else 0
        desc.receive_body_colliders = 1 if receive_body_colliders else 0
        desc.receive_global_forces = 1 if receive_global_forces else 0
        desc.feedback_to_bodies = 1 if feedback_to_bodies else 0
        desc.feedback_strength = float(feedback_strength)

        dom_id = self.world.attach_cloth_solver(cloth_or_handle, desc)
        if dom_id >= 0:
            self.external_cloths[hkey] = (cloth_or_handle, dom_id, desc)
        return dom_id

    def detach_external_cloth(self, cloth_or_handle) -> bool:
        if self.world is None or cloth_or_handle is None:
            return False
        hkey = self._handle_key(cloth_or_handle)
        ok = self.world.detach_cloth_solver(cloth_or_handle)
        self.external_cloths.pop(hkey, None)
        return ok

    def step(self, dt: float) -> Dict[str, Any]:
        if self.world is None or dt <= 1e-6:
            return {}
        self.world.step(float(dt))
        st = self.world.get_stats()
        self.last_stats_dict = {
            "rigid_domain_count": int(st.rigid_domain_count),
            "cloth_domain_count": int(st.cloth_domain_count),
            "shared_collider_count": int(st.shared_collider_count),
            "coupled_body_collider_count": int(st.coupled_body_collider_count),
            "lockstep_slices_executed": int(st.lockstep_slices_executed),
            "total_active_contacts": int(st.total_active_contacts),
            "step_us": float(st.step_us),
            "rigid_us": float(st.rigid_us),
            "cloth_us": float(st.cloth_us),
            "coupling_us": float(st.coupling_us),
        }
        return self.last_stats_dict


class GlobalXPBDCoordinator:
    """Singleton coordinator managing per-owner ManagedGlobalWorld instances."""

    _instance: Optional["GlobalXPBDCoordinator"] = None

    def __init__(self) -> None:
        self._worlds: Dict[int, ManagedGlobalWorld] = {}

    @classmethod
    def get_instance(cls) -> "GlobalXPBDCoordinator":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @staticmethod
    def _owner_uid(owner_obj) -> int:
        if owner_obj is None:
            return 0
        return int(getattr(owner_obj, "session_uid", id(owner_obj)))

    def get_world(self, owner_obj) -> Optional[ManagedGlobalWorld]:
        return self._worlds.get(self._owner_uid(owner_obj))

    def get_or_create_world(self, owner_obj, lib_path: Optional[str] = None) -> ManagedGlobalWorld:
        uid = self._owner_uid(owner_obj)
        mw = self._worlds.get(uid)
        if mw is None:
            mw = ManagedGlobalWorld(uid, lib_path=lib_path)
            self._worlds[uid] = mw
        return mw

    def remove_world(self, owner_obj_or_uid) -> None:
        uid = int(owner_obj_or_uid) if isinstance(owner_obj_or_uid, int) else self._owner_uid(owner_obj_or_uid)
        mw = self._worlds.pop(uid, None)
        if mw is not None:
            mw.close()

    def prune_missing_uids(self, live_uids: set) -> None:
        for uid in list(self._worlds.keys()):
            if uid != 0 and uid not in live_uids:
                self._worlds[uid].close()
                del self._worlds[uid]

    def clear_all(self) -> None:
        for mw in self._worlds.values():
            mw.close()
        self._worlds.clear()


class GlobalSolverService:
    """Public duck-typed service published into bpy.app.driver_namespace['__xpbd_global_solver__'].

    Derived addons (e.g. xpbd_anim_assist FBIK, experimental cloth/hair plugins) interact solely
    through this lightweight object without importing xpbd_bone_physics modules directly.
    """

    version: int = 1

    def __init__(self, coordinator: GlobalXPBDCoordinator) -> None:
        self._coordinator = coordinator

    @staticmethod
    def _resolve_lib_path() -> Optional[str]:
        from .manager import SimulationManager

        return SimulationManager._dll_override_path()

    def is_available(self) -> bool:
        try:
            lp = self._resolve_lib_path()
            return has_global_world_api(lp) and has_fbik_api(lp)
        except Exception:
            return False

    def capi_version(self) -> int:
        lib = load_xpbd_capi(self._resolve_lib_path())
        return int(lib.xpbd_capi_version())

    def get_native_lib(self):
        return load_xpbd_capi(self._resolve_lib_path())

    def get_coordinator(self) -> GlobalXPBDCoordinator:
        return self._coordinator

    def attach_rigid_domain(
        self,
        arm_obj,
        solver_or_handle,
        *,
        kind: Any = "FBIK_BODY",
        enabled: bool = True,
        step_in_world: bool = False,
        export_colliders_to_bone: Optional[bool] = None,
        export_colliders_to_cloth: Optional[bool] = None,
        export_collider_layer: int = 1,
        export_dynamic_only: bool = False,
        collider_radius_scale: float = 1.0,
        receive_shared_colliders: bool = True,
        receive_global_forces: bool = False,
    ) -> int:
        mw = self._coordinator.get_or_create_world(arm_obj, lib_path=self._resolve_lib_path())
        return mw.attach_external_rigid(
            solver_or_handle,
            kind=kind,
            enabled=enabled,
            step_in_world=step_in_world,
            export_colliders_to_bone=export_colliders_to_bone,
            export_colliders_to_cloth=export_colliders_to_cloth,
            export_collider_layer=export_collider_layer,
            export_dynamic_only=export_dynamic_only,
            collider_radius_scale=collider_radius_scale,
            receive_shared_colliders=receive_shared_colliders,
            receive_global_forces=receive_global_forces,
        )

    def detach_rigid_domain(self, arm_obj, solver_or_handle) -> bool:
        mw = self._coordinator.get_world(arm_obj)
        if mw is None:
            return False
        return mw.detach_external_rigid(solver_or_handle)

    def attach_cloth_domain(self, owner_obj, cloth_or_handle, **kwargs) -> int:
        mw = self._coordinator.get_or_create_world(owner_obj, lib_path=self._resolve_lib_path())
        return mw.attach_external_cloth(cloth_or_handle, **kwargs)

    def detach_cloth_domain(self, owner_obj, cloth_or_handle) -> bool:
        mw = self._coordinator.get_world(owner_obj)
        if mw is None:
            return False
        return mw.detach_external_cloth(cloth_or_handle)

    def set_coupling_config(self, owner_obj, **kwargs) -> bool:
        mw = self._coordinator.get_or_create_world(owner_obj, lib_path=self._resolve_lib_path())
        return mw.configure_coupling(**kwargs)

    def get_world_stats(self, owner_obj) -> Dict[str, Any]:
        mw = self._coordinator.get_world(owner_obj)
        if mw is None:
            return {}
        return dict(mw.last_stats_dict)

    def notify_derived_pose_updated(
        self,
        arm_obj,
        dt: float = 1.0 / 60.0,
        reset_vel: bool = False,
        refresh_kin_fk: bool = True,
    ) -> bool:
        """Notify the global solver that a derived addon (e.g. FBIK) updated core poses on arm_obj.

        When xpbd_bone_physics is enabled and not frozen/paused on arm_obj, immediately steps
        secondary bone physics + cloth domains through the Armature's unified XpbdGlobalWorld
        so hair, ribbons, and garments follow live in lockstep.
        """
        if arm_obj is None or not hasattr(arm_obj, "xpbd_bone_physics"):
            return False
        sim_pg = arm_obj.xpbd_bone_physics
        if not getattr(sim_pg, "enabled", False) or getattr(sim_pg, "freeze_sim", False):
            return False
        if not getattr(sim_pg, "is_setup", False) and not getattr(sim_pg, "cloth_meshes", ()):
            return False
        from .manager import SimulationManager

        mgr = SimulationManager.get_instance()
        if mgr._is_updating or mgr._baking_active:
            return False
        mgr._is_updating = True
        try:
            sess = mgr.get_or_create_session(arm_obj)
            sess.step_and_write_back(
                arm_obj,
                max(1.0 / 240.0, min(float(dt), float(sim_pg.max_delta))),
                reset_vel=reset_vel,
                frame_changed=False,
                update_view_layer=False,
                refresh_kin_fk=refresh_kin_fk,
            )
            return True
        except Exception:
            return False
        finally:
            mgr._is_updating = False


def register_global_solver_service() -> GlobalSolverService:
    coord = GlobalXPBDCoordinator.get_instance()
    svc = GlobalSolverService(coord)
    bpy.app.driver_namespace[GLOBAL_SOLVER_NAMESPACE_KEY] = svc
    mod = types.ModuleType(GLOBAL_SOLVER_NAMESPACE_KEY)
    mod.service = svc
    sys.modules[GLOBAL_SOLVER_NAMESPACE_KEY] = mod
    return svc


def unregister_global_solver_service() -> None:
    try:
        bpy.app.driver_namespace.pop(GLOBAL_SOLVER_NAMESPACE_KEY, None)
    except Exception:
        pass
    try:
        sys.modules.pop(GLOBAL_SOLVER_NAMESPACE_KEY, None)
    except Exception:
        pass
    GlobalXPBDCoordinator.get_instance().clear_all()
