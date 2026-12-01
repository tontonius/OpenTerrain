//! The mouse cursor during a grab (macOS): hide it and keep it pinned where
//! the drag started, so the drag never runs into the edge of the screen.

use std::ffi::c_void;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScreenPoint {
    x: f64,
    y: f64,
}

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    fn CGEventCreate(source: *const c_void) -> *mut c_void;
    fn CGEventGetLocation(event: *const c_void) -> ScreenPoint;
    fn CGWarpMouseCursorPosition(point: ScreenPoint) -> i32;
    fn CGAssociateMouseAndMouseCursorPosition(connected: u32) -> i32;
    fn CGDisplayHideCursor(display: u32) -> i32;
    fn CGDisplayShowCursor(display: u32) -> i32;
}

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFRelease(object: *const c_void);
}

/// Where the cursor is now, in global screen points.
pub fn location() -> Option<ScreenPoint> {
    // SAFETY: a null source makes an event carrying the current location;
    // it is released right after reading it.
    unsafe {
        let event = CGEventCreate(std::ptr::null());
        if event.is_null() {
            return None;
        }
        let point = CGEventGetLocation(event);
        CFRelease(event);
        Some(point)
    }
}

/// Move the cursor to `point` without an event, and keep reporting moves
/// right away (a warp otherwise pauses mouse events for a moment).
pub fn warp(point: ScreenPoint) {
    // SAFETY: plain CoreGraphics calls with value arguments.
    unsafe {
        CGWarpMouseCursorPosition(point);
        CGAssociateMouseAndMouseCursorPosition(1);
    }
}

/// Hide the cursor; each call needs one [`show`].
pub fn hide() {
    // SAFETY: as above; 0 is the main display.
    unsafe {
        CGDisplayHideCursor(0);
    }
}

pub fn show() {
    // SAFETY: as above.
    unsafe {
        CGDisplayShowCursor(0);
    }
}
