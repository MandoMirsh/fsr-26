# topic_utils.py

def get_prefix(robot_type: str, robot_index: int) -> str:
    """
    Returns full prefix like 'tb3_1' or 'jck1_2'
    """
    if robot_type == "tb3":
        return f"tb3_{robot_index}"
    elif robot_type == "jck":
        return f"jck1_{robot_index}"
    else:
        raise ValueError(f"Unknown robot type: {robot_type}")


def generate_camera_topic_name(robot_type: str, robot_index: int) -> str:
    prefix = get_prefix(robot_type, robot_index)
    return f"/{prefix}/{prefix}_camera/image_raw"


def generate_detection_topic_name(robot_type: str, robot_index: int) -> str:
    prefix = get_prefix(robot_type, robot_index)
    return f"/{prefix}/detections"


def generate_detection_json_topic_name(robot_type: str, robot_index: int) -> str:
    prefix = get_prefix(robot_type, robot_index)
    return f"/{prefix}/detections_json"


def generate_detection_text_topic_name(robot_type: str, robot_index: int) -> str:
    prefix = get_prefix(robot_type, robot_index)
    return f"/{prefix}/detections_text"


def generate_frame_id(robot_type: str, robot_index: int) -> str:
    prefix = get_prefix(robot_type, robot_index)
    return f"{prefix}_camera"