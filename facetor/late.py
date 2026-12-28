# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Alanéo Houssart
#
# ***** BEGIN GPL LICENSE BLOCK *****
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
#
# ***** END GPL LICENSE BLOCK *****

"""The wheel turned several notches in a row on a part that takes long to change: the number follows
in the header, the part is changed once, when the wheel stops. A quick part is changed at every notch."""

import time

SLOW = 0.2          # seconds: when the last change took longer, the next notches wait
PAUSE = 0.12        # seconds without a notch: the wheel has stopped
STEP = 0.03         # seconds between two looks at the wheel
# events that neither make the change nor need it done
QUIET = {"TIMER", "MOUSEMOVE", "INBETWEEN_MOUSEMOVE", "LEFT_SHIFT", "RIGHT_SHIFT", "LEFT_CTRL", "RIGHT_CTRL",
         "LEFT_ALT", "RIGHT_ALT", "OSKEY", "ESC", "RIGHTMOUSE"}


def pending(op):
    """A notch was turned and the part isn't changed yet."""
    return getattr(op, "_late", None) is not None


def wait(op, context):
    """A notch was turned: True when the change waits for the next ones, False to make it now."""
    if getattr(op, "_took", 0.0) < SLOW:
        return False
    if not pending(op):
        add = getattr(context.window_manager, "event_timer_add", None)
        if add is None:
            return False
        op._late = add(STEP, window=context.window)
    # the time it is handled, not the time it was turned: notches turned during a change come all
    # together after it
    op._late_at = time.perf_counter()
    op._err = ""        # it was about another number
    return True


def due(op):
    return time.perf_counter() - op._late_at >= PAUSE


def done(op, context):
    """The change is being made, or the tool ends: nothing waits any more."""
    if pending(op):
        context.window_manager.event_timer_remove(op._late)
        op._late = None
