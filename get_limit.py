#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import xml.etree.ElementTree as ET

URDF_PATH = "/home/songhat/Downloads/X2_URDF-v1.3.0/X2_URDF-v1.3.0/x2_ultra.urdf"

# soft range = 0.9 * original range
SOFT_RATIO = 0.9


def compute_soft_limits(lower: float, upper: float, soft_ratio: float = 0.9):
    """
    把原始 [lower, upper] 按中心对称缩成 soft_ratio 倍范围。
    例如 soft_ratio=0.9，则两边各缩 5%.
    """
    center = 0.5 * (lower + upper)
    half_range = 0.5 * (upper - lower)
    soft_half_range = soft_ratio * half_range
    soft_lower = center - soft_half_range
    soft_upper = center + soft_half_range
    return soft_lower, soft_upper


def read_all_joint_limits_from_urdf(urdf_path: str):
    tree = ET.parse(urdf_path)
    root = tree.getroot()

    joints_info = []

    for joint in root.findall("joint"):
        name = joint.attrib.get("name", "")
        joint_type = joint.attrib.get("type", "")

        limit_elem = joint.find("limit")

        lower = None
        upper = None
        effort = None
        velocity = None
        soft_lower = None
        soft_upper = None

        if limit_elem is not None:
            if "lower" in limit_elem.attrib:
                lower = float(limit_elem.attrib["lower"])
            if "upper" in limit_elem.attrib:
                upper = float(limit_elem.attrib["upper"])
            if "effort" in limit_elem.attrib:
                effort = float(limit_elem.attrib["effort"])
            if "velocity" in limit_elem.attrib:
                velocity = float(limit_elem.attrib["velocity"])

            if lower is not None and upper is not None:
                soft_lower, soft_upper = compute_soft_limits(lower, upper, SOFT_RATIO)

        joints_info.append({
            "name": name,
            "type": joint_type,
            "lower": lower,
            "upper": upper,
            "soft_lower": soft_lower,
            "soft_upper": soft_upper,
            "effort": effort,
            "velocity": velocity,
        })

    return joints_info


def main():
    joints_info = read_all_joint_limits_from_urdf(URDF_PATH)

    print(f"URDF: {URDF_PATH}")
    print(f"soft range ratio: {SOFT_RATIO}")
    print()

    for info in joints_info:
        print(f"Joint: {info['name']}")
        print(f"  type       : {info['type']}")
        print(f"  lower      : {info['lower']}")
        print(f"  upper      : {info['upper']}")
        print(f"  soft_lower : {info['soft_lower']}")
        print(f"  soft_upper : {info['soft_upper']}")
        print(f"  effort     : {info['effort']}")
        print(f"  velocity   : {info['velocity']}")
        print()

    print("As Python dict:\n")
    print("JOINT_LIMITS = {")
    for info in joints_info:
        print(
            f'    "{info["name"]}": '
            f'{{"lower": {info["lower"]}, "upper": {info["upper"]}, '
            f'"soft_lower": {info["soft_lower"]}, "soft_upper": {info["soft_upper"]}}},'
        )
    print("}")


if __name__ == "__main__":
    main()