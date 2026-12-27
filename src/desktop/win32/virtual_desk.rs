//! Per-Monitor v2 virtual desktop mapping, ZoomClick inverse projection, DPI token budget, and UIPI guard.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VirtualDesktopBounds {
    pub vx: i32,
    pub vy: i32,
    pub vw: i32,
    pub vh: i32,
}

#[cfg(target_os = "windows")]
pub const SENDINPUT_ABS_VIRTUAL: u32 = {
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        MOUSEEVENTF_ABSOLUTE, MOUSEEVENTF_VIRTUALDESK,
    };
    MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK
};
#[cfg(not(target_os = "windows"))]
pub const SENDINPUT_ABS_VIRTUAL: u32 = 0x8000 | 0x4000;

/// Maps physical screen pixels (including negative-X monitors) to SendInput 0..=65535.
pub fn physical_to_sendinput(x_phys: i32, y_phys: i32, b: VirtualDesktopBounds) -> (i32, i32) {
    let map = |v: i32, origin: i32, span: i32| -> i32 {
        if span <= 1 {
            return 0;
        }
        let n = (f64::from(v - origin) * 65_535.0 / (f64::from(span) - 1.0)).round();
        n.clamp(0.0, 65_535.0) as i32
    };
    (map(x_phys, b.vx, b.vw), map(y_phys, b.vy, b.vh))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZoomClickInverseMap {
    /// DWMWA_EXTENDED_FRAME_BOUNDS: (left, top, right, bottom)
    pub frame: (i32, i32, i32, i32),
    pub crop_origin: (i32, i32),
    pub crop_size: u32,
}

impl ZoomClickInverseMap {
    pub fn to_physical(&self, nx: f64, ny: f64) -> (i32, i32) {
        let s = f64::from(self.crop_size);
        let x = (f64::from(self.crop_origin.0) + nx.clamp(0.0, 1.0) * s).round() as i32;
        let y = (f64::from(self.crop_origin.1) + ny.clamp(0.0, 1.0) * s).round() as i32;
        (
            x.clamp(self.frame.0, self.frame.2 - 1),
            y.clamp(self.frame.1, self.frame.3 - 1),
        )
    }

    pub fn to_sendinput(&self, nx: f64, ny: f64, desk: VirtualDesktopBounds) -> (i32, i32) {
        let (px, py) = self.to_physical(nx, ny);
        physical_to_sendinput(px, py, desk)
    }
}

/// Returns `(B_tok, B_tok * 1024)` using logical-pixel area normalized to 1080p @ 96 DPI.
pub fn dpi_adaptive_token_budget(rect_w: u32, rect_h: u32, dpi: u32) -> (u32, u32) {
    let scale = f64::from(dpi.max(96)) / 96.0;
    let a_log = (f64::from(rect_w) * f64::from(rect_h)) / (scale * scale);
    let b_tok = (480.0 * (a_log / (1920.0 * 1080.0)).sqrt())
        .round()
        .clamp(480.0, 880.0) as u32;
    (b_tok, b_tok * 1024)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UipiGuardResult {
    Allowed,
    HumanTakeoverRequired {
        target_il: u32,
        self_il: u32,
        target_elevated: bool,
    },
}

pub fn evaluate_uipi_guard(
    self_il: u32,
    self_elevated: bool,
    target_il: u32,
    target_elevated: bool,
) -> UipiGuardResult {
    if target_il > self_il || (target_elevated && !self_elevated) {
        UipiGuardResult::HumanTakeoverRequired {
            target_il,
            self_il,
            target_elevated,
        }
    } else {
        UipiGuardResult::Allowed
    }
}

#[cfg(target_os = "windows")]
pub fn check_uipi_elevation_guard(
    target_hwnd: windows_sys::Win32::Foundation::HWND,
) -> UipiGuardResult {
    use std::{
        os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle},
        ptr::null_mut,
    };
    use windows_sys::Win32::{
        Foundation::HANDLE,
        Security::{
            GetSidSubAuthority, GetSidSubAuthorityCount, GetTokenInformation, IsValidSid,
            SECURITY_MAX_SID_SIZE, TOKEN_ELEVATION, TOKEN_MANDATORY_LABEL, TOKEN_QUERY,
            TokenElevation, TokenIntegrityLevel,
        },
        System::Threading::{
            GetCurrentProcess, OpenProcess, OpenProcessToken, PROCESS_QUERY_LIMITED_INFORMATION,
        },
        UI::WindowsAndMessaging::GetWindowThreadProcessId,
    };

    unsafe fn query(proc_h: HANDLE) -> Option<(u32, bool)> {
        let mut tok = null_mut();
        if unsafe { OpenProcessToken(proc_h, TOKEN_QUERY, &mut tok) } == 0 {
            return None;
        }
        let tok = unsafe { OwnedHandle::from_raw_handle(tok) };
        let mut elev = TOKEN_ELEVATION::default();
        let mut ret = 0u32;
        if unsafe {
            GetTokenInformation(
                tok.as_raw_handle(),
                TokenElevation,
                (&raw mut elev).cast(),
                size_of::<TOKEN_ELEVATION>() as u32,
                &mut ret,
            )
        } == 0
        {
            return None;
        }
        #[repr(C)]
        struct Label {
            hdr: TOKEN_MANDATORY_LABEL,
            sid: [u8; SECURITY_MAX_SID_SIZE as usize],
        }
        let mut lbl = Label {
            hdr: TOKEN_MANDATORY_LABEL::default(),
            sid: [0; SECURITY_MAX_SID_SIZE as usize],
        };
        if unsafe {
            GetTokenInformation(
                tok.as_raw_handle(),
                TokenIntegrityLevel,
                (&raw mut lbl).cast(),
                size_of::<Label>() as u32,
                &mut ret,
            )
        } == 0
        {
            return None;
        }
        let sid = lbl.hdr.Label.Sid;
        if sid.is_null() || unsafe { IsValidSid(sid) } == 0 {
            return None;
        }
        let idx = unsafe { *GetSidSubAuthorityCount(sid) }.checked_sub(1)?;
        Some((
            unsafe { *GetSidSubAuthority(sid, u32::from(idx)) },
            elev.TokenIsElevated != 0,
        ))
    }

    let Some((self_il, self_elev)) = (unsafe { query(GetCurrentProcess()) }) else {
        return UipiGuardResult::HumanTakeoverRequired {
            target_il: u32::MAX,
            self_il: 0,
            target_elevated: true,
        };
    };
    let mut pid = 0u32;
    if unsafe { GetWindowThreadProcessId(target_hwnd, &mut pid) } == 0 || pid == 0 {
        return UipiGuardResult::HumanTakeoverRequired {
            target_il: u32::MAX,
            self_il,
            target_elevated: true,
        };
    }
    let h = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
    if h.is_null() {
        return UipiGuardResult::HumanTakeoverRequired {
            target_il: u32::MAX,
            self_il,
            target_elevated: true,
        };
    }
    let proc_h = unsafe { OwnedHandle::from_raw_handle(h) };
    match unsafe { query(proc_h.as_raw_handle()) } {
        Some((t_il, t_elev)) => evaluate_uipi_guard(self_il, self_elev, t_il, t_elev),
        None => UipiGuardResult::HumanTakeoverRequired {
            target_il: u32::MAX,
            self_il,
            target_elevated: true,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn negative_x_monitor_zoomclick_and_sendinput() {
        let desk = VirtualDesktopBounds {
            vx: -1920,
            vy: 0,
            vw: 5760,
            vh: 2160,
        };
        let zc = ZoomClickInverseMap {
            frame: (-1800, 100, -200, 1000),
            crop_origin: (-1656, 294),
            crop_size: 512,
        };
        assert_eq!(zc.to_physical(0.5, 0.5), (-1400, 550));
        assert_eq!(zc.to_sendinput(0.5, 0.5, desk), (5917, 16695));
        assert_eq!(dpi_adaptive_token_budget(1600, 900, 144), (480, 480 * 1024));
        assert_eq!(SENDINPUT_ABS_VIRTUAL, 0x8000 | 0x4000);
    }

    #[test]
    fn uipi_guard_blocks_elevated_or_higher_il() {
        assert_eq!(
            evaluate_uipi_guard(0x2000, false, 0x2000, false),
            UipiGuardResult::Allowed
        );
        assert!(matches!(
            evaluate_uipi_guard(0x2000, false, 0x3000, true),
            UipiGuardResult::HumanTakeoverRequired { .. }
        ));
        assert!(matches!(
            evaluate_uipi_guard(0x2000, false, 0x2000, true),
            UipiGuardResult::HumanTakeoverRequired { .. }
        ));
    }
}
