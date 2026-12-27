//! CaMeL data-flow isolation policy and stateless Windows AppContainer +
//! Job Object sandbox launcher for CoAct-1 actions over a host named pipe.

use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use super::policy::{PolicyDecision, ReviewReason, ReviewSource};

/// Well-known Windows SID for `ALL APPLICATION PACKAGES`.
pub const ALL_APP_PACKAGES_SID: &str = "S-1-15-2-1";

/// CaMeL taint lattice. `UntrustedExternal` dominates `TrustedUser`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaintLabel {
    TrustedUser,
    UntrustedExternal,
}

impl TaintLabel {
    #[inline]
    pub const fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::UntrustedExternal, _) | (_, Self::UntrustedExternal) => Self::UntrustedExternal,
            (Self::TrustedUser, Self::TrustedUser) => Self::TrustedUser,
        }
    }

    #[inline]
    pub const fn is_untrusted(self) -> bool {
        matches!(self, Self::UntrustedExternal)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CaMeLValue<T> {
    pub value: T,
    pub taint: TaintLabel,
}

impl<T> CaMeLValue<T> {
    pub const fn trusted(value: T) -> Self {
        Self {
            value,
            taint: TaintLabel::TrustedUser,
        }
    }

    pub const fn untrusted(value: T) -> Self {
        Self {
            value,
            taint: TaintLabel::UntrustedExternal,
        }
    }

    pub fn map<U>(self, f: impl FnOnce(T) -> U) -> CaMeLValue<U> {
        CaMeLValue {
            value: f(self.value),
            taint: self.taint,
        }
    }

    pub fn combine<U, R>(self, other: CaMeLValue<U>, f: impl FnOnce(T, U) -> R) -> CaMeLValue<R> {
        CaMeLValue {
            value: f(self.value, other.value),
            taint: self.taint.join(other.taint),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CoActAction {
    LocalPythonRead {
        code: CaMeLValue<String>,
        reads: Vec<PathBuf>,
    },
    LocalCsvRead {
        path: CaMeLValue<PathBuf>,
    },
    LocalPdfRead {
        path: CaMeLValue<PathBuf>,
    },
    LocalDomRead {
        target: CaMeLValue<String>,
    },
    Network {
        url: CaMeLValue<String>,
    },
    Shell {
        command: CaMeLValue<String>,
    },
    ExternalWrite {
        path: CaMeLValue<PathBuf>,
        payload_taint: TaintLabel,
    },
    Delete {
        path: CaMeLValue<PathBuf>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CoActClassification {
    AutonomousReadOnly,
    RequiresLocalConfirm(ConfirmTrigger),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConfirmTrigger {
    NetworkAccess,
    ShellExecution,
    ExternalWrite,
    DeleteOperation,
    CredentialPathAccess,
    UntrustedDataFlow,
    PythonPrivilegeEscape,
}

impl CoActClassification {
    pub const fn to_policy_decision(self) -> PolicyDecision {
        match self {
            Self::AutonomousReadOnly => PolicyDecision::Pass,
            Self::RequiresLocalConfirm(_) => PolicyDecision::RequireReview {
                source: ReviewSource::LocalPolicy,
                reason: ReviewReason::ActionRestricted,
            },
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SandboxPolicy {
    pub read_allowlist: Vec<PathBuf>,
    pub credential_markers: Vec<String>,
    pub max_active_processes: u32,
    pub container_name: String,
}

impl Default for SandboxPolicy {
    fn default() -> Self {
        Self {
            read_allowlist: Vec::new(),
            credential_markers: vec![
                ".ssh".into(),
                ".aws".into(),
                ".gnupg".into(),
                ".env".into(),
                "id_rsa".into(),
                "id_ed25519".into(),
                "credentials".into(),
                "login data".into(),
                "cookies".into(),
                "web data".into(),
                "keychain".into(),
                "vault".into(),
                "secrets".into(),
                "sam".into(),
                "system32\\config".into(),
            ],
            max_active_processes: 1,
            container_name: "GuiOwlLocal.CoAct1.Sandbox".into(),
        }
    }
}

impl SandboxPolicy {
    pub fn is_credential_path(&self, path: &Path) -> bool {
        let normalized = path
            .to_string_lossy()
            .to_ascii_lowercase()
            .replace('/', "\\");
        self.credential_markers.iter().any(|marker| {
            let m = marker.to_ascii_lowercase().replace('/', "\\");
            normalized.contains(&m)
        })
    }

    fn normalize_lexically(path: &Path) -> PathBuf {
        let mut out = PathBuf::new();
        for comp in path.components() {
            match comp {
                Component::CurDir => {}
                Component::ParentDir => {
                    out.pop();
                }
                other => out.push(other.as_os_str()),
            }
        }
        out
    }

    /// Fail-closed read allowlist check with lexical `..` normalization.
    fn within_read_allowlist(&self, path: &Path) -> bool {
        if self.read_allowlist.is_empty() {
            return false;
        }
        let norm_path = Self::normalize_lexically(path);
        self.read_allowlist
            .iter()
            .any(|root| norm_path.starts_with(Self::normalize_lexically(root)))
    }

    /// Defense-in-depth static pre-filter (OS AppContainer + JobObject enforces hard containment).
    fn python_requests_privilege_escape(code: &str) -> bool {
        let lower = code.to_ascii_lowercase();
        const FORBIDDEN_MARKERS: &[&str] = &[
            "import socket",
            "from socket",
            "import urllib",
            "from urllib",
            "import http",
            "from http",
            "import requests",
            "import httpx",
            "import subprocess",
            "from subprocess",
            "os.system",
            "os.popen",
            "os.remove",
            "os.unlink",
            "os.rmdir",
            "shutil.rmtree",
            "ctypes",
            "winreg",
            "open(",
            "__import__",
            "importlib",
            "exec(",
            "eval(",
        ];
        FORBIDDEN_MARKERS.iter().any(|m| lower.contains(m))
    }

    pub fn classify(&self, action: &CoActAction) -> CoActClassification {
        use CoActClassification::{AutonomousReadOnly, RequiresLocalConfirm};

        match action {
            CoActAction::Network { .. } => RequiresLocalConfirm(ConfirmTrigger::NetworkAccess),
            CoActAction::Shell { .. } => RequiresLocalConfirm(ConfirmTrigger::ShellExecution),
            CoActAction::ExternalWrite { path, .. } => {
                if self.is_credential_path(&path.value) {
                    RequiresLocalConfirm(ConfirmTrigger::CredentialPathAccess)
                } else {
                    RequiresLocalConfirm(ConfirmTrigger::ExternalWrite)
                }
            }
            CoActAction::Delete { path } => {
                if self.is_credential_path(&path.value) {
                    RequiresLocalConfirm(ConfirmTrigger::CredentialPathAccess)
                } else {
                    RequiresLocalConfirm(ConfirmTrigger::DeleteOperation)
                }
            }
            CoActAction::LocalPythonRead { code, reads } => {
                if reads.iter().any(|p| self.is_credential_path(p)) {
                    return RequiresLocalConfirm(ConfirmTrigger::CredentialPathAccess);
                }
                if reads.iter().any(|p| !self.within_read_allowlist(p)) {
                    return RequiresLocalConfirm(ConfirmTrigger::ExternalWrite);
                }
                if code.taint.is_untrusted() {
                    return RequiresLocalConfirm(ConfirmTrigger::UntrustedDataFlow);
                }
                if Self::python_requests_privilege_escape(&code.value) {
                    return RequiresLocalConfirm(ConfirmTrigger::PythonPrivilegeEscape);
                }
                AutonomousReadOnly
            }
            CoActAction::LocalCsvRead { path } | CoActAction::LocalPdfRead { path } => {
                if self.is_credential_path(&path.value) {
                    return RequiresLocalConfirm(ConfirmTrigger::CredentialPathAccess);
                }
                if path.taint.is_untrusted() {
                    return RequiresLocalConfirm(ConfirmTrigger::UntrustedDataFlow);
                }
                if !self.within_read_allowlist(&path.value) {
                    return RequiresLocalConfirm(ConfirmTrigger::ExternalWrite);
                }
                AutonomousReadOnly
            }
            CoActAction::LocalDomRead { target } => {
                if target.taint.is_untrusted() {
                    RequiresLocalConfirm(ConfirmTrigger::UntrustedDataFlow)
                } else {
                    AutonomousReadOnly
                }
            }
        }
    }
}

pub fn build_appcontainer_pipe_sddl(owner_sid: &str) -> String {
    format!("O:{owner_sid}D:P(A;;GA;;;{owner_sid})(A;;GRGW;;;{ALL_APP_PACKAGES_SID})\0")
}

#[derive(Debug, Error)]
pub enum SandboxError {
    #[error("AppContainer sandbox is only supported on Windows")]
    UnsupportedPlatform,
    #[error("invalid named pipe endpoint: {0}")]
    InvalidPipeEndpoint(String),
    #[error("action requires local confirmation: {0:?}")]
    ConfirmationRequired(ConfirmTrigger),
    #[error("AppContainer profile creation/derivation failed (code {0:#x})")]
    ProfileFailed(i32),
    #[error("Job Object containment failed")]
    JobContainmentFailed,
    #[error("sandbox process spawn failed")]
    SpawnFailed,
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

#[derive(Clone, Debug)]
pub struct LaunchSpec {
    pub program: PathBuf,
    pub args: Vec<String>,
    pub work_dir: PathBuf,
    pub pipe_endpoint: PathBuf,
    pub policy: SandboxPolicy,
}

#[cfg(target_os = "windows")]
pub struct SandboxedProcess {
    _child: std::os::windows::io::OwnedHandle,
    job: std::os::windows::io::OwnedHandle,
    pub pipe: tokio::net::windows::named_pipe::NamedPipeServer,
}

#[cfg(target_os = "windows")]
mod win {
    use std::{
        ffi::c_void,
        io,
        os::windows::{
            ffi::OsStrExt,
            io::{AsRawHandle, FromRawHandle, OwnedHandle},
        },
        path::Path,
        ptr::{null, null_mut},
    };

    use tokio::net::windows::named_pipe::{NamedPipeServer, ServerOptions};
    use windows_sys::Win32::{
        Foundation::LocalFree,
        System::{
            JobObjects::{
                AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_ACTIVE_PROCESS,
                JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
                JobObjectExtendedLimitInformation, SetInformationJobObject, TerminateJobObject,
            },
            Threading::{
                CREATE_NO_WINDOW, CREATE_SUSPENDED, CREATE_UNICODE_ENVIRONMENT, CreateProcessW,
                DeleteProcThreadAttributeList, EXTENDED_STARTUPINFO_PRESENT,
                InitializeProcThreadAttributeList, PROCESS_INFORMATION, ResumeThread,
                STARTUPINFOEXW, TerminateProcess, UpdateProcThreadAttribute,
            },
        },
    };

    use super::{LaunchSpec, SandboxError, SandboxedProcess, build_appcontainer_pipe_sddl};

    const PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES: usize = 0x0002_0009;
    const SDDL_REVISION_1: u32 = 1;
    const E_ALREADY_EXISTS_HRESULT: i32 = 0x8007_00B7_u32 as i32;

    #[repr(C)]
    struct SecurityAttributes {
        length: u32,
        descriptor: *mut c_void,
        inherit_handle: i32,
    }

    #[repr(C)]
    struct SecurityCapabilities {
        app_container_sid: *mut c_void,
        capabilities: *mut c_void,
        capability_count: u32,
        reserved: u32,
    }

    #[link(name = "advapi32")]
    unsafe extern "system" {
        fn ConvertStringSecurityDescriptorToSecurityDescriptorA(
            sddl: *const u8,
            revision: u32,
            descriptor: *mut *mut c_void,
            size: *mut u32,
        ) -> i32;
        fn FreeSid(sid: *mut c_void) -> *mut c_void;
    }

    #[link(name = "userenv")]
    unsafe extern "system" {
        fn CreateAppContainerProfile(
            app_container_name: *const u16,
            display_name: *const u16,
            description: *const u16,
            capabilities: *const c_void,
            capability_count: u32,
            sid_app_container_sid: *mut *mut c_void,
        ) -> i32;
        fn DeriveAppContainerSidFromAppContainerName(
            app_container_name: *const u16,
            sid_app_container_sid: *mut *mut c_void,
        ) -> i32;
    }

    struct AppContainerSid(*mut c_void);

    impl Drop for AppContainerSid {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    FreeSid(self.0);
                }
            }
        }
    }

    fn to_wide_nul(s: &str) -> Vec<u16> {
        s.encode_utf16().chain([0]).collect()
    }

    fn derive_or_create_sid(name: &str) -> Result<AppContainerSid, SandboxError> {
        let wide_name = to_wide_nul(name);
        let wide_display = to_wide_nul("GuiOwlLocal CoAct-1 Sandbox");
        let wide_desc = to_wide_nul("Stateless default-deny AppContainer worker");
        let mut sid = null_mut();
        let hr = unsafe {
            CreateAppContainerProfile(
                wide_name.as_ptr(),
                wide_display.as_ptr(),
                wide_desc.as_ptr(),
                null(),
                0,
                &mut sid,
            )
        };
        if hr >= 0 && !sid.is_null() {
            return Ok(AppContainerSid(sid));
        }
        if hr == E_ALREADY_EXISTS_HRESULT {
            let hr2 =
                unsafe { DeriveAppContainerSidFromAppContainerName(wide_name.as_ptr(), &mut sid) };
            if hr2 >= 0 && !sid.is_null() {
                return Ok(AppContainerSid(sid));
            }
            return Err(SandboxError::ProfileFailed(hr2));
        }
        Err(SandboxError::ProfileFailed(hr))
    }

    fn create_host_pipe(endpoint: &Path, owner_sid: &str) -> Result<NamedPipeServer, SandboxError> {
        if !endpoint.starts_with(r"\\.\pipe") {
            return Err(SandboxError::InvalidPipeEndpoint(
                endpoint.display().to_string(),
            ));
        }
        let sddl = build_appcontainer_pipe_sddl(owner_sid);
        let mut attrs = SecurityAttributes {
            length: size_of::<SecurityAttributes>() as u32,
            descriptor: null_mut(),
            inherit_handle: 0,
        };
        unsafe {
            if ConvertStringSecurityDescriptorToSecurityDescriptorA(
                sddl.as_ptr(),
                SDDL_REVISION_1,
                &mut attrs.descriptor,
                null_mut(),
            ) == 0
            {
                return Err(io::Error::last_os_error().into());
            }
            let result = ServerOptions::new()
                .first_pipe_instance(true)
                .reject_remote_clients(true)
                .create_with_security_attributes_raw(endpoint, (&raw mut attrs).cast());
            LocalFree(attrs.descriptor);
            Ok(result?)
        }
    }

    fn create_job(max_active_processes: u32) -> Result<OwnedHandle, SandboxError> {
        unsafe {
            let raw = CreateJobObjectW(null(), null());
            if raw.is_null() {
                return Err(SandboxError::JobContainmentFailed);
            }
            let job = OwnedHandle::from_raw_handle(raw);
            let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
            limits.BasicLimitInformation.LimitFlags =
                JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_ACTIVE_PROCESS;
            limits.BasicLimitInformation.ActiveProcessLimit = max_active_processes.max(1);
            if SetInformationJobObject(
                raw,
                JobObjectExtendedLimitInformation,
                (&raw const limits).cast(),
                size_of_val(&limits) as u32,
            ) == 0
            {
                return Err(SandboxError::JobContainmentFailed);
            }
            Ok(job)
        }
    }

    fn build_cmdline(program: &Path, args: &[String]) -> Vec<u16> {
        let mut out = Vec::new();
        out.push(b'"' as u16);
        out.extend(program.as_os_str().encode_wide());
        out.push(b'"' as u16);
        for arg in args {
            out.push(b' ' as u16);
            out.push(b'"' as u16);
            out.extend(arg.encode_utf16());
            out.push(b'"' as u16);
        }
        out.push(0);
        out
    }

    pub(super) fn launch(spec: &LaunchSpec) -> Result<SandboxedProcess, SandboxError> {
        let owner_sid = crate::daemon::ipc::Listener::user_sid()?;
        let pipe = create_host_pipe(&spec.pipe_endpoint, &owner_sid)?;
        let sid = derive_or_create_sid(&spec.policy.container_name)?;
        let job = create_job(spec.policy.max_active_processes)?;
        let caps = SecurityCapabilities {
            app_container_sid: sid.0,
            capabilities: null_mut(),
            capability_count: 0,
            reserved: 0,
        };
        let mut cmdline = build_cmdline(&spec.program, &spec.args);
        let cwd: Vec<u16> = spec
            .work_dir
            .as_os_str()
            .encode_wide()
            .chain([0])
            .collect();
        let env_block: [u16; 2] = [0, 0];
        let mut startup = STARTUPINFOEXW::default();
        startup.StartupInfo.cb = size_of::<STARTUPINFOEXW>() as u32;
        let mut info = PROCESS_INFORMATION::default();

        unsafe {
            let mut bytes = 0;
            InitializeProcThreadAttributeList(null_mut(), 1, 0, &mut bytes);
            let mut storage = vec![0usize; bytes.div_ceil(size_of::<usize>())];
            let attributes = storage.as_mut_ptr().cast();
            if bytes == 0 || InitializeProcThreadAttributeList(attributes, 1, 0, &mut bytes) == 0 {
                return Err(SandboxError::SpawnFailed);
            }
            startup.lpAttributeList = attributes;
            let ok_attr = UpdateProcThreadAttribute(
                attributes,
                0,
                PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES,
                (&raw const caps).cast(),
                size_of::<SecurityCapabilities>(),
                null_mut(),
                null(),
            ) != 0;
            let created = ok_attr
                && CreateProcessW(
                    null(),
                    cmdline.as_mut_ptr(),
                    null(),
                    null(),
                    0,
                    CREATE_SUSPENDED
                        | CREATE_NO_WINDOW
                        | CREATE_UNICODE_ENVIRONMENT
                        | EXTENDED_STARTUPINFO_PRESENT,
                    env_block.as_ptr().cast(),
                    cwd.as_ptr(),
                    &startup.StartupInfo,
                    &mut info,
                ) != 0;
            DeleteProcThreadAttributeList(attributes);
            if !created {
                return Err(SandboxError::SpawnFailed);
            }
            let _child = OwnedHandle::from_raw_handle(info.hProcess);
            let thread = OwnedHandle::from_raw_handle(info.hThread);
            if AssignProcessToJobObject(job.as_raw_handle(), _child.as_raw_handle()) == 0
                || ResumeThread(thread.as_raw_handle()) == u32::MAX
            {
                TerminateProcess(_child.as_raw_handle(), 1);
                return Err(SandboxError::JobContainmentFailed);
            }
            Ok(SandboxedProcess { _child, job, pipe })
        }
    }

    impl Drop for SandboxedProcess {
        fn drop(&mut self) {
            unsafe {
                TerminateJobObject(self.job.as_raw_handle(), 1);
            }
        }
    }
}

#[cfg(target_os = "windows")]
pub fn launch_sandboxed(spec: &LaunchSpec) -> Result<SandboxedProcess, SandboxError> {
    win::launch(spec)
}

#[cfg(not(target_os = "windows"))]
pub struct SandboxedProcess;

#[cfg(not(target_os = "windows"))]
pub fn launch_sandboxed(_spec: &LaunchSpec) -> Result<SandboxedProcess, SandboxError> {
    Err(SandboxError::UnsupportedPlatform)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn camel_taint_and_coact_classification() {
        let mut policy = SandboxPolicy::default();
        policy.read_allowlist.push(PathBuf::from("/workspace"));

        // Fail-closed on traversal outside allowlist
        let traversal = CoActAction::LocalCsvRead {
            path: CaMeLValue::trusted(PathBuf::from("/workspace/../etc/passwd")),
        };
        assert!(matches!(
            policy.classify(&traversal),
            CoActClassification::RequiresLocalConfirm(ConfirmTrigger::ExternalWrite)
        ));

        // Clean read inside allowlist
        let clean = CoActAction::LocalCsvRead {
            path: CaMeLValue::trusted(PathBuf::from("/workspace/data.csv")),
        };
        assert_eq!(
            policy.classify(&clean),
            CoActClassification::AutonomousReadOnly
        );

        // Credential path blocked even inside allowlist
        let cred = CoActAction::LocalPdfRead {
            path: CaMeLValue::trusted(PathBuf::from("/workspace/.ssh/id_rsa")),
        };
        assert_eq!(
            policy.classify(&cred),
            CoActClassification::RequiresLocalConfirm(ConfirmTrigger::CredentialPathAccess)
        );

        // Untrusted code blocked
        let tainted_py = CoActAction::LocalPythonRead {
            code: CaMeLValue::untrusted("print(1)".into()),
            reads: vec![],
        };
        assert_eq!(
            policy.classify(&tainted_py),
            CoActClassification::RequiresLocalConfirm(ConfirmTrigger::UntrustedDataFlow)
        );

        // Network always confirms
        let net = CoActAction::Network {
            url: CaMeLValue::trusted("https://example.com".into()),
        };
        assert_eq!(
            policy.classify(&net),
            CoActClassification::RequiresLocalConfirm(ConfirmTrigger::NetworkAccess)
        );
    }

    #[test]
    fn empty_allowlist_fails_closed() {
        let policy = SandboxPolicy::default();
        let read = CoActAction::LocalCsvRead {
            path: CaMeLValue::trusted(PathBuf::from("/workspace/data.csv")),
        };
        assert!(matches!(
            policy.classify(&read),
            CoActClassification::RequiresLocalConfirm(_)
        ));
    }

    #[test]
    fn sddl_contains_all_app_packages() {
        let sddl = build_appcontainer_pipe_sddl("S-1-5-21-1-2-3-1001");
        assert!(sddl.contains("S-1-15-2-1"));
        assert!(sddl.ends_with('\0'));
    }
}
