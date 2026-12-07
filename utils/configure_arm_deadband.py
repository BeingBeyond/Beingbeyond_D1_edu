"""配置机械臂六个关节的双向死区，完成后归位并关闭连接。"""
import argparse
import math
import os
from pathlib import Path
import re
import stat
import sys
import time
DEFAULT_DEADBAND = 5

class _Settings:
    _channels = (21, 22, 23, 24, 25, 26)
    _targets = (11, 12) + _channels
    _fields = (26, 27)
    _guard = 55
    _baudrate = 1000000
    _pattern = re.compile('=\\s*([-+]?\\d+(?:\\.\\d+)?)')

    @staticmethod
    def _port_users(device):
        target = os.stat(device)
        users = []
        try:
            processes = list(Path('/proc').iterdir())
        except OSError:
            return users
        for process in processes:
            if not process.name.isdigit():
                continue
            try:
                for fd in (process / 'fd').iterdir():
                    try:
                        opened = fd.stat()
                        if stat.S_ISCHR(opened.st_mode) and opened.st_rdev == target.st_rdev:
                            users.append(process.name)
                            break
                    except OSError:
                        continue
            except OSError:
                continue
        return users

    @classmethod
    def _check_input(cls, port):
        deadline = time.monotonic() + 1.2
        consecutive = 0
        pending = bytearray()
        while time.monotonic() < deadline:
            pending.extend(port.read_until(b'\n', 512))
            while b'\n' in pending:
                raw, _, rest = pending.partition(b'\n')
                pending = bytearray(rest)
                line = raw.decode('ascii', errors='replace')
                values = cls._pattern.findall(line.split('ANGLES:', 1)[1]) if 'ANGLES:' in line else []
                consecutive = consecutive + 1 if len(values) == 6 and all((math.isfinite(float(value)) for value in values)) else 0
                if consecutive >= 3:
                    return True
            if len(pending) > 4096:
                pending.clear()
                consecutive = 0
        return False

    @staticmethod
    def _valid(data, channel):
        for start in range(max(0, len(data) - 6)):
            frame = data[start:start + 7]
            if frame[:2] == b'\xff\xff' and frame[2] == channel and (frame[3] == 3) and (frame[4] == 0) and (frame[5] == channel) and (sum(frame[2:]) & 255 == 255):
                return True
        return False

    @staticmethod
    def _error(data, channel):
        for start in range(max(0, len(data) - 5)):
            if data[start:start + 3] != b'\xff\xff' + bytes((channel,)):
                continue
            length = data[start + 3]
            frame = data[start:start + length + 4]
            if length in (2, 3) and len(frame) == length + 4 and (sum(frame[2:]) & 255 == 255) and frame[4]:
                return frame[4]
        return None

    @classmethod
    def _verify(cls, port):
        for index, channel in enumerate(cls._targets):
            matched = False
            for _ in range(2):
                port.reset_input_buffer()
                packet = bytes((channel, 4, 2, 5, 1))
                port.write(b'\xff\xff' + packet + bytes((~sum(packet) & 255,)))
                data = bytearray()
                deadline = time.monotonic() + 0.12
                while time.monotonic() < deadline:
                    data.extend(port.read(32))
                    error = cls._error(data, channel)
                    if error is not None:
                        label = f'头部关节 {index + 1}' if index < 2 else f'机械臂关节 {index - 1}'
                        raise RuntimeError(f'{label}报告故障 0x{error:02x}')
                    if cls._valid(data, channel):
                        matched = True
                        break
                if matched:
                    break
            if not matched:
                return False
        return True

    @classmethod
    def _verify_port(cls, device):
        import serial
        users = cls._port_users(device)
        if users:
            raise RuntimeError(f"端口正在被进程 {', '.join(users)} 使用")
        port = serial.Serial(port=None, baudrate=115200, timeout=0.03, write_timeout=0.15, exclusive=True)
        port.dtr = False
        port.rts = False
        port.port = device
        try:
            port.open()
            if cls._check_input(port):
                return False
            port.baudrate = cls._baudrate
            return cls._verify(port)
        finally:
            port.close()

    @classmethod
    def _resolve_device(cls, device):
        if device != 'auto':
            if not cls._verify_port(device):
                raise RuntimeError('指定端口未通过头臂控制器校验，请核对设备连接')
            return device
        from serial.tools import list_ports
        candidates = {os.path.realpath(info.device) for info in list_ports.comports() if (info.vid, info.pid) == (6790, 21971)}
        matches, failures = ([], [])
        for port in sorted(candidates):
            try:
                if cls._verify_port(port):
                    matches.append(port)
            except Exception:
                failures.append(port)
        if failures:
            raise RuntimeError(f"无法检查候选端口 {', '.join(failures)}；请检查占用和权限，或用 --dev 指定端口")
        if len(matches) != 1:
            raise RuntimeError('无法唯一识别头臂控制器；请检查连接，或用 --dev 指定端口')
        return matches[0]

    @classmethod
    def _configure(cls, robot, value, log):
        connection = robot._core._bus
        originals = []
        for index, channel in enumerate(cls._channels, 1):
            try:
                original = tuple((connection.read1(channel, address) for address in cls._fields))
            except Exception:
                raise RuntimeError(f'机械臂关节 {index}：读取死区失败，请检查连接') from None
            originals.append(original)
            log(f'机械臂关节 {index} 原始双向死区：{original[0]}/{original[1]}')
        for index, (channel, original) in enumerate(zip(cls._channels, originals), 1):
            if original == (value, value):
                log(f'机械臂关节 {index}：已为 {value}/{value}，跳过写入')
                continue
            try:
                try:
                    connection.write1(channel, cls._guard, 0)
                    for address in cls._fields:
                        connection.write1(channel, address, value)
                finally:
                    connection.write1(channel, cls._guard, 1)
                verified = tuple((connection.read1(channel, address) for address in cls._fields))
            except Exception:
                raise RuntimeError(f'机械臂关节 {index}：配置失败，请检查连接；已完成的配置会保留') from None
            if verified != (value, value):
                raise RuntimeError(f'机械臂关节 {index}：死区校验不一致，已停止后续配置')
            log(f'机械臂关节 {index}：已设置并校验为 {value}/{value}')
        return originals

def configure_arm_deadband(device='auto', deadband=DEFAULT_DEADBAND, log=print):
    if type(deadband) is not int or not 0 <= deadband <= 30:
        raise ValueError('死区必须为 0～30 的整数')
    from beingbeyond_d1_edu_sdk import HeadArmRobot
    selected = _Settings._resolve_device(device)
    log(f'已确认头臂控制器：{selected}')
    log('警告：操作真实机器人，结束时会归位，请保持实体急停按钮可触及。')
    try:
        robot = HeadArmRobot(dev=selected, baudrate=_Settings._baudrate, return_delay=None)
    except Exception:
        raise RuntimeError('头臂控制器初始化失败，请检查设备状态和连接') from None
    try:
        return _Settings._configure(robot, deadband, log)
    finally:
        log('正在执行归位关闭流程……')
        try:
            robot.home_and_close()
        except Exception:
            raise RuntimeError('归位关闭流程异常，请检查机器人状态') from None
        log('归位关闭流程已返回，请确认机器人最终姿态。')

def _deadband_value(text):
    try:
        value = int(text)
    except ValueError:
        value = -1
    if not 0 <= value <= 30:
        raise argparse.ArgumentTypeError('死区必须为 0～30 的整数')
    return value

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dev', default='auto', help='头臂串口，默认自动识别')
    parser.add_argument('--deadband', type=_deadband_value, default=DEFAULT_DEADBAND, help='双向死区，0～30，默认 5（非角度）')
    args = parser.parse_args(argv)
    try:
        configure_arm_deadband(args.dev, args.deadband)
    except ImportError:
        print('错误：缺少运行依赖，请在已安装 D1 SDK 和 pyserial 的环境中运行。', file=sys.stderr)
        return 1
    except Exception as exc:
        message = str(exc) if isinstance(exc, (RuntimeError, ValueError)) else '设备连接失败，请检查端口、权限和占用情况'
        print(f'错误：{message}', file=sys.stderr)
        return 1
    print('机械臂死区配置完成。')
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
