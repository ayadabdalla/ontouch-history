"""
Desk management utilities for pylibfranka.

This module provides a simplified interface for common robot operations using
pylibfranka, inspired by the rcsss Desk interface. Unlike rcsss which uses the
web-based Desk interface, this module provides direct FCI control.

Note: Since pylibfranka uses direct FCI control, there is no token-based access
management or web interface. The robot must be in FCI mode (activated via the
physical Desk interface) before using these functions.
"""

import base64
import dataclasses
import hashlib
import json as json_module
import logging
import ssl
import threading
import time
from typing import Callable, Literal
from urllib import parse

import numpy as np
import requests
from requests.packages import urllib3  # type: ignore[attr-defined]
from websockets.sync.client import connect

from pylibfranka import Robot, Gripper, CartesianPose, JointPositions

_logger = logging.getLogger("desk_pylibfranka")

TOKEN_PATH = "~/.pylibfranka/token.conf"
"""
Path to the configuration file holding known control tokens.
"""

# Default home position for FR3 robot (in radians)
DEFAULT_HOME_POSITION = [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785]


def home(
    ip: str,
    username: str,
    password: str,
    shut: bool,
    unlock: bool = False,
    home_position: list = None,
):
    """
    Move the robot to home position and open/close gripper.
    
    Args:
        ip: Robot IP address
        username: Desk username
        password: Desk password
        shut: If True, close the gripper; if False, open it
        unlock: If True, unlock the brakes first
        home_position: Custom home position (defaults to DEFAULT_HOME_POSITION)
    """
    with Desk.fci(ip, username, password, unlock=unlock):
        robot = Robot(ip)
        gripper = Gripper(ip)
        
        # Set default collision behavior
        _set_default_collision_behavior(robot)
        
        # Move gripper
        if shut:
            gripper.move(0.0, 0.1)  # Close
        else:
            gripper.move(0.08, 0.1)  # Open
        
        # Move to home position
        _move_to_joint_position(robot, home_position or DEFAULT_HOME_POSITION)


def info(ip: str, username: str, password: str, include_hand: bool = False):
    """
    Print current robot state information.
    
    Args:
        ip: Robot IP address
        username: Desk username
        password: Desk password
        include_hand: If True, also print gripper information
    """
    with Desk.fci(ip, username, password):
        robot = Robot(ip)
        state = robot.read_once()
        
        print("Robot info:")
        print("Current cartesian position:")
        pose_matrix = np.array(state.O_T_EE).reshape(4, 4, order='F')
        print(f"  Position: {pose_matrix[:3, 3].tolist()}")
        print(f"  Rotation: {pose_matrix[:3, :3].tolist()}")
        
        print("Current joint position:")
        print(f"  {state.q.tolist()}")
        
        if include_hand:
            gripper = Gripper(ip)
            gripper_state = gripper.read_once()
            print("Gripper info:")
            print(f"  Current width: {gripper_state.width:.4f} m")
            print(f"  Max width: {gripper_state.max_width:.4f} m")
            print(f"  Is grasped: {gripper_state.is_grasped}")


def lock(ip: str, username: str, password: str):
    """
    Lock the robot brakes via the Desk interface.
    
    Args:
        ip: Robot IP address
        username: Desk username
        password: Desk password
    """
    with Desk(ip, username, password) as d:
        d.lock()


def unlock(ip: str, username: str, password: str):
    """
    Unlock the robot brakes via the Desk interface.
    
    Args:
        ip: Robot IP address
        username: Desk username
        password: Desk password
    """
    with Desk(ip, username, password) as d:
        d.unlock()


def guiding_mode(
    ip: str, username: str, password: str, disable: bool = False, unlock: bool = False
):
    """
    Enable or disable guiding mode via the Desk interface.
    
    Args:
        ip: Robot IP address
        username: Desk username
        password: Desk password
        disable: If True, disable guiding mode; if False, enable it
        unlock: If True, unlock the brakes
    """
    with Desk(ip, username, password) as d:
        if disable:
            d.disable_guiding_mode()
            if unlock:
                d.lock()
        else:
            if unlock:
                d.unlock()
            d.enable_guiding_mode()


def shutdown(ip: str, username: str, password: str):
    """
    Shutdown the robot control unit via the Desk interface.
    
    Args:
        ip: Robot IP address
        username: Desk username
        password: Desk password
    """
    d = Desk(ip, username, password)
    d.take_control(force=True)
    d.lock()
    d.shutdown()


def _set_default_collision_behavior(robot: Robot):
    """Set reasonable default collision detection thresholds."""
    try:
        lower_torque_thresholds = [200.0, 200.0, 180.0, 180.0, 160.0, 140.0, 120.0]
        upper_torque_thresholds = [200.0, 200.0, 180.0, 180.0, 160.0, 140.0, 120.0]
        lower_force_thresholds = [200.0, 200.0, 200.0, 250.0, 250.0, 250.0]
        upper_force_thresholds = [200.0, 200.0, 200.0, 250.0, 250.0, 250.0]
        
        robot.set_collision_behavior(
            lower_torque_thresholds,
            upper_torque_thresholds,
            lower_force_thresholds,
            upper_force_thresholds,
        )
    except Exception as e:
        _logger.warning(f"Could not set collision behavior: {e}")


def _move_to_joint_position(
    robot: Robot,
    target_position: list,
    speed_factor: float = 0.2,
    timeout: float = 10.0,
):
    """
    Move robot to target joint position using a simple controller.
    
    Args:
        robot: Robot instance
        target_position: Target joint positions (7 values)
        speed_factor: Movement speed factor (0-1)
        timeout: Maximum time allowed for movement
    """
    import time
    
    target = np.array(target_position)
    start_time = time.time()
    
    def motion_generator(robot_state, duration):
        current = np.array(robot_state.q)
        
        # Check if we've reached the target or timed out
        error = np.linalg.norm(target - current)
        elapsed = time.time() - start_time
        
        if error < 0.01 or elapsed > timeout:
            return None
        
        # Simple proportional control
        velocity = (target - current) * speed_factor
        max_vel = 0.5  # rad/s
        velocity = np.clip(velocity, -max_vel, max_vel)
        
        return JointPositions(velocity.tolist())
    
    try:
        robot.control(motion_generator, controller_mode="joint_velocity")
    except Exception as e:
        _logger.error(f"Error moving to joint position: {e}")


@dataclasses.dataclass
class Token:
    """
    Represents a Desk token owned by a user.
    """

    id: str = ""
    owned_by: str = ""
    token: str = ""


class DummyResourceManager:
    """Dummy context manager for compatibility."""
    
    def __enter__(self):
        pass

    def __exit__(self, *args):
        pass


class Desk:
    """
    Connects to the control unit running the web-based Desk interface
    to manage the robot. Use this class to interact with the Desk
    from Python, e.g. if you use a headless setup. This interface
    supports common tasks such as unlocking the brakes, activating
    the FCI etc.

    Newer versions of the system software use role-based access
    management to allow only one user to be in control of the Desk
    at a time. The controlling user is authenticated using a token.
    The :py:class:`Desk` class saves those token in :py:obj:`TOKEN_PATH`
    and will use them when reconnecting to the Desk, retaking control.
    Without a token, control of a Desk can only be taken, if there is
    no active claim or the controlling user explicitly relinquishes control.
    If the controlling user's token is lost, a user can take control
    forcefully (cf. :py:func:`Desk.take_control`) but needs to confirm
    physical access to the robot by pressing the circle button on the
    robot's Pilot interface.

    Can also be used as a context manager to ensure that control is
    taken and released correctly.
    """

    def __init__(self, hostname: str, username: str, password: str) -> None:
        urllib3.disable_warnings()
        self._session = requests.Session()
        self._session.verify = False
        self._hostname = hostname
        self._username = username
        self._password = password
        self._logged_in = False
        self._token = Token()
        self._listening = False
        self._listen_thread: threading.Thread | None = None

        # the following variables might be out of sync
        self.guiding_mode_enabled = False
        self.fci_enabled = False
        self.locked = True
        self._button_states = {
            "circle": False,
            "cross": False,
            "check": False,
            "left": False,
            "right": False,
            "down": False,
            "up": False,
        }
        self.login()

    def __enter__(self) -> "Desk":
        self.take_control(force=True)
        return self

    def __exit__(self, *args):
        self.stop_listen()
        self.release_control()

    @classmethod
    def fci(
        cls,
        hostname: str,
        username: str,
        password: str,
        unlock: bool = False,
        lock_when_done: bool = False,
        guiding_mode_when_done: bool = True,
    ) -> "FCI":
        """
        Create a context manager for FCI control.
        
        Args:
            hostname: Robot IP address
            username: Desk username
            password: Desk password
            unlock: If True, unlock brakes on entry
            lock_when_done: If True, lock brakes on exit
            guiding_mode_when_done: If True, enable guiding mode on exit
            
        Returns:
            FCI context manager
        """
        return FCI(
            cls(hostname, username, password),
            unlock,
            lock_when_done=lock_when_done,
            guiding_mode_when_done=guiding_mode_when_done,
        )

    @classmethod
    def guiding_mode(
        cls, hostname: str, username: str, password: str, unlock: bool = False
    ) -> "GuidingMode":
        """
        Create a context manager for guiding mode.
        
        Args:
            hostname: Robot IP address
            username: Desk username
            password: Desk password
            unlock: If True, unlock brakes on entry
            
        Returns:
            GuidingMode context manager
        """
        return GuidingMode(cls(hostname, username, password), unlock)

    def lock(self, force: bool = True) -> None:
        """
        Locks the brakes. API call blocks until the brakes are locked.
        
        Args:
            force: If True, force the lock operation
        """
        self._request("post", "/desk/api/joints/lock", files={"force": force})  # type: ignore[dict-item]
        self.locked = True
        _logger.info("Brakes locked")

    def unlock(self, force: bool = True) -> None:
        """
        Unlocks the brakes. API call blocks until the brakes are unlocked.
        
        Args:
            force: If True, force the unlock operation
        """
        self._request(
            "post",
            "/desk/api/joints/unlock",
            files={"force": force},  # type: ignore[dict-item]
            headers={"X-Control-Token": self._token.token},
        )
        self.locked = False
        _logger.info("Brakes unlocked")

    def enable_guiding_mode(self) -> None:
        """
        Enables guiding mode which deactivates robot control.
        """
        self._request(
            "post",
            "/desk/api/operating-mode/programming",
            headers={"X-Control-Token": self._token.token},
        )
        self.guiding_mode_enabled = True
        _logger.info("Guiding mode enabled")

    def disable_guiding_mode(self) -> None:
        """
        Disables guiding mode and activates robot control.
        """
        self._request(
            "post",
            "/desk/api/operating-mode/execution",
            headers={"X-Control-Token": self._token.token},
        )
        self.guiding_mode_enabled = False
        _logger.info("Guiding mode disabled")

    def reboot(self) -> None:
        """
        Reboots the robot hardware (this will close open connections).
        """
        self._request("post", "/admin/api/reboot", headers={"X-Control-Token": self._token.token})
        self.guiding_mode_enabled = False
        self.fci_enabled = False
        _logger.info("Robot rebooting")

    def shutdown(self) -> None:
        """
        Shuts down the robot hardware (this will close open connections).
        """
        self._request(
            "post",
            "/admin/api/shutdown",
            headers={"X-Control-Token": self._token.token},
        )
        self.guiding_mode_enabled = False
        self.fci_enabled = False
        _logger.info("Robot shutting down")

    def activate_fci(self) -> None:
        """
        Activates the Franka Control Interface (FCI). Note that the
        brakes must be unlocked first. For older Desk versions, this
        function does nothing.
        """
        self._request(
            "post",
            "/desk/api/system/fci",
            headers={"X-Control-Token": self._token.token},
        )
        # sleep needed to make sure fci has really been activated on the frankas side
        time.sleep(0.5)
        self.fci_enabled = True
        _logger.info("FCI activated")

    def deactivate_fci(self) -> None:
        """
        Deactivates the Franka Control Interface (FCI). For older
        Desk versions, this function does nothing.
        """
        self._request(
            "delete",
            "/admin/api/control-token/fci",
            headers={"X-Control-Token": self._token.token},
            json={"token": self._token.token},
        )
        self.fci_enabled = False
        _logger.info("FCI deactivated")

    def take_control(self, force: bool = False) -> bool:
        """
        Takes control of the Desk, generating a new control token and saving it.
        If `force` is set to True, control can be taken forcefully even if another
        user is already in control. However, the user will have to press the circle
        button on the robot's Pilot within an allotted amount of time to confirm
        physical access.

        For legacy versions of the Desk, this function does nothing.
        
        Args:
            force: If True, forcefully take control (requires button confirmation)
            
        Returns:
            True if control was successfully taken, False otherwise
        """
        active = self._get_active_token()

        # we already have control
        if active.id != "" and self._token.id == active.id:
            _logger.info("Retaken control.")
            return True

        # someone else has control and we dont want to force
        if active.id != "" and not force:
            _logger.warning("Cannot take control. User %s is in control.", active.owned_by)
            return False

        response = self._request(
            "post",
            f'/admin/api/control-token/request{"?force" if force else ""}',
            json={"requestedBy": self._username},
        ).json()

        if active.id == "":
            _logger.info("No active token.")
        else:
            # someone else has control and want to force
            timeout = self._request("get", "/admin/api/safety").json()["tokenForceTimeout"]
            _logger.warning(
                "You have %d seconds to confirm control by pressing circle button on robot.",
                timeout,
            )
            with connect(
                f"wss://{self._hostname}/desk/api/navigation/events",
                server_hostname="robot.franka.de",
                additional_headers={"authorization": self._session.cookies.get("authorization")},  # type: ignore[arg-type]
            ) as websocket:
                while True:
                    event: dict = json_module.loads(websocket.recv(timeout))
                    if event["circle"]:
                        break
        self._token = Token(str(response["id"]), self._username, response["token"])
        _logger.info("Taken control.")
        return True

    def release_control(self) -> None:
        """
        Explicitly relinquish control of the Desk. This will allow
        other users to take control or transfer control to the next
        user if there is an active queue of control requests.
        """
        _logger.info("Releasing control.")
        try:
            self._request(
                "delete",
                "/admin/api/control-token",
                headers={"X-Control-Token": self._token.token},
                json={"token": self._token.token},
            )
        except ConnectionError as err:
            if "ControlTokenUnknown" in str(err):
                _logger.warning("Control release failed. Not in control.")
            else:
                raise err
        self._token = Token()

    @staticmethod
    def encode_password(username: str, password: str) -> str:
        """
        Encodes the password into the form needed to log into the Desk interface.
        
        Args:
            username: Desk username
            password: Desk password
            
        Returns:
            Encoded password string
        """
        bytes_str = ",".join(
            [str(b) for b in hashlib.sha256((f"{password}#{username}@franka").encode("utf-8")).digest()]
        )
        return base64.encodebytes(bytes_str.encode("utf-8")).decode("utf-8")

    def login(self) -> None:
        """
        Uses the object's instance parameters to log into the Desk.
        The :py:class:`Desk` class's constructor will try to connect
        and login automatically.
        """
        login = self._request(
            "post",
            "/admin/api/login",
            json={
                "login": self._username,
                "password": self.encode_password(self._username, self._password),
            },
        )
        self._session.cookies.set("authorization", login.text)
        self._logged_in = True
        _logger.info("Login successful.")

    def logout(self) -> None:
        """
        Logs the current user out of the Desk. API calls will no longer
        be possible.
        """
        self._request("post", "/admin/api/logout")
        self._session.cookies.clear()
        self._logged_in = False
        _logger.info("Logout successful.")

    def _get_active_token(self) -> Token:
        """Get the currently active control token."""
        token = Token()
        response = self._request("get", "/admin/api/control-token").json()
        if response["activeToken"] is not None:
            token.id = str(response["activeToken"]["id"])
            token.owned_by = response["activeToken"]["ownedBy"]
        return token

    def has_control(self) -> bool:
        """
        Returns:
            bool: True if this instance is in control of the Desk.
        """
        return self._token.id == self._get_active_token().id

    def _request(
        self,
        method: Literal["post", "get", "delete"],
        url: str,
        json: dict = None,
        headers: dict = None,
        files: dict = None,
        data: bytes = None,
    ) -> requests.Response:
        """Make an HTTP request to the Desk API."""
        fun = getattr(self._session, method)
        response: requests.Response = fun(
            parse.urljoin(f"https://{self._hostname}", url),
            json=json,
            headers=headers,
            files=files,
            data=data,
        )
        if response.status_code != 200:
            _logger.error(
                "Request %s %s failed with status code %d and response %s",
                method,
                url,
                response.status_code,
                response.text,
            )
            raise ConnectionError(response.text)
        return response

    def _listen(self, callback: Callable, timeout: float):
        """Internal method to listen for Pilot button events."""
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        with connect(
            f"wss://{self._hostname}/desk/api/navigation/events",
            ssl_context=ctx,
            additional_headers={"authorization": self._session.cookies.get("authorization")},  # type: ignore[arg-type]
        ) as websocket:
            self._listening = True
            while self._listening:
                try:
                    event: dict[str, bool] = json_module.loads(websocket.recv(timeout))
                    # detect button click event
                    pressed_buttons = []
                    for key, value in event.items():
                        if not value and value != self._button_states[key]:
                            # button click event detected
                            pressed_buttons.append(key)
                        self._button_states[key] = value
                    if len(pressed_buttons) > 0:
                        _logger.info("Buttons %s pressed", str(pressed_buttons))
                        callback(self._hostname, pressed_buttons)
                except TimeoutError:
                    pass

    def listen(self, callback: Callable) -> None:
        """
        Starts a thread listening to Pilot button events. All the Pilot buttons,
        except for the `Pilot Mode` button can be captured. Make sure Pilot Mode is
        set to Desk instead of End-Effector to receive direction key events. You can
        change the Pilot mode by pressing the `Pilot Mode` button or changing the mode
        in the Desk. Events will be triggered while buttons are pressed down or released.

        Args:
            callback: Callback function that is called whenever a button event is received from the
                Desk. The callback receives two arguments: the hostname and a list of button names
                that were pressed.
                The possible buttons are: `circle`, `cross`, `check`, `left`, `right`, `down`,
                and `up`.
        """
        self._listen_thread = threading.Thread(target=self._listen, args=(callback, 1.0))
        self._listen_thread.start()

    def stop_listen(self) -> None:
        """
        Stop listener thread (cf. :py:func:`Desk.listen`).
        """
        self._listening = False
        if self._listen_thread is not None:
            self._listen_thread.join()


class FCI:
    """
    Can be used as a context manager to activate the Franka Control Interface (FCI).
    
    Example:
        >>> with Desk.fci("192.168.1.100", "admin", "password", unlock=True) as desk:
        ...     robot = Robot("192.168.1.100")
        ...     # Use robot for FCI control
    """

    def __init__(
        self,
        desk: Desk,
        unlock: bool = False,
        lock_when_done: bool = True,
        guiding_mode_when_done: bool = True,
    ):
        self.desk = desk
        self.unlock = unlock
        self.lock_when_done = lock_when_done
        self.guiding_mode_when_done = guiding_mode_when_done

    def __enter__(self) -> Desk:
        self.desk.__enter__()
        if self.unlock:
            self.desk.unlock()
        self.desk.disable_guiding_mode()
        self.desk.activate_fci()
        return self.desk

    def __exit__(self, *args):
        self.desk.deactivate_fci()
        if self.lock_when_done:
            self.desk.lock()
        if self.guiding_mode_when_done:
            self.desk.enable_guiding_mode()

        self.desk.__exit__()


class GuidingMode:
    """
    Can be used as a context manager to enable or disable guiding mode.
    
    Example:
        >>> with Desk.guiding_mode("192.168.1.100", "admin", "password", unlock=True) as desk:
        ...     # Robot is now in guiding mode - you can manually move it
        ...     input("Press enter to continue...")
    """

    def __init__(self, desk: Desk, unlock: bool = False):
        self.desk = desk
        self.unlock = unlock

    def __enter__(self) -> Desk:
        self.desk.__enter__()
        if self.unlock:
            self.desk.unlock()
        self.desk.activate_fci()
        self.desk.enable_guiding_mode()
        return self.desk

    def __exit__(self, *args):
        self.desk.disable_guiding_mode()
        self.desk.__exit__()
