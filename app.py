import streamlit as st
import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw
from collections import Counter
from pathlib import Path
import math
import hashlib
import re
import tempfile
import os
import io

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI Indoor Scene Understanding",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 AI Indoor Scene Understanding & 2D Digital Twin")
st.write(
    "An AI-assisted indoor scene analysis prototype using a pretrained "
    "YOLOv8 Nano object detector. It estimates room type from detected "
    "objects and visualizes image-space relationships, layouts, and a "
    "conceptual 3D-style scene."
)


MODEL_PATH = Path("models/yolov8n.onnx")

# --------------------------------------------------
# COCO CLASS LABELS
# --------------------------------------------------

CLASS_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane",
    "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat",
    "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon",
    "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
    "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet",
    "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator",
    "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush"
]

# --------------------------------------------------
# LOAD ONNX MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        st.error(f"Model not found: {MODEL_PATH}")
        st.stop()

    return ort.InferenceSession(
        str(MODEL_PATH),
        providers=["CPUExecutionProvider"]
    )


# --------------------------------------------------
# IMAGE PREPROCESSING
# --------------------------------------------------

def preprocess_image(image, input_width, input_height):

    resized = cv2.resize(
        image,
        (input_width, input_height)
    )

    input_image = resized.astype(np.float32) / 255.0
    input_image = np.transpose(input_image, (2, 0, 1))
    input_image = np.expand_dims(input_image, axis=0)

    return input_image


# --------------------------------------------------
# OBJECT DETECTION
# --------------------------------------------------

def detect_objects(image, session, confidence_threshold):

    original_height, original_width = image.shape[:2]

    input_details = session.get_inputs()[0]
    input_shape = input_details.shape

    input_height = input_shape[2]
    input_width = input_shape[3]

    input_tensor = preprocess_image(
        image,
        input_width,
        input_height
    )

    outputs = session.run(
        None,
        {input_details.name: input_tensor}
    )

    predictions = outputs[0]

    if predictions.ndim == 3:
        predictions = predictions[0]

    if predictions.shape[0] < predictions.shape[1]:
        predictions = predictions.T

    boxes = []
    scores = []
    class_ids = []

    scale_x = original_width / input_width
    scale_y = original_height / input_height

    for prediction in predictions:

        if len(prediction) < 5:
            continue

        class_scores = prediction[4:]
        class_id = int(np.argmax(class_scores))
        confidence = float(class_scores[class_id])

        if confidence < confidence_threshold:
            continue

        if class_id >= len(CLASS_NAMES):
            continue

        center_x, center_y, width, height = prediction[:4]

        x1 = int((center_x - width / 2) * scale_x)
        y1 = int((center_y - height / 2) * scale_y)
        x2 = int((center_x + width / 2) * scale_x)
        y2 = int((center_y + height / 2) * scale_y)

        x1 = max(0, min(x1, original_width - 1))
        y1 = max(0, min(y1, original_height - 1))
        x2 = max(0, min(x2, original_width - 1))
        y2 = max(0, min(y2, original_height - 1))

        if x2 <= x1 or y2 <= y1:
            continue

        boxes.append([x1, y1, x2 - x1, y2 - y1])
        scores.append(confidence)
        class_ids.append(class_id)

    detections = []

    if boxes:

        indices = cv2.dnn.NMSBoxes(
            boxes,
            scores,
            confidence_threshold,
            0.45
        )

        if len(indices) > 0:

            for index in np.array(indices).flatten():

                x, y, width, height = boxes[index]

                detections.append({
                    "class": CLASS_NAMES[class_ids[index]],
                    "confidence": scores[index],
                    "box": [
                        int(x),
                        int(y),
                        int(x + width),
                        int(y + height)
                    ]
                })

    return detections


# --------------------------------------------------
# DRAW ALL DETECTIONS
# --------------------------------------------------

def draw_detections(image, detections):

    result = image.copy()

    for detection in detections:

        x1, y1, x2, y2 = detection["box"]

        label = (
            f'{detection["class"]} '
            f'{detection["confidence"]:.2f}'
        )

        cv2.rectangle(
            result,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            result,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    return result


# --------------------------------------------------
# INTERACTIVE OBJECT SEARCH
# --------------------------------------------------

def draw_object_search(image, detections, selected_object):

    result = image.copy()

    matching = [
        item for item in detections
        if item["class"] == selected_object
    ]

    for detection in detections:

        if detection["class"] == selected_object:
            continue

        x1, y1, x2, y2 = detection["box"]

        cv2.rectangle(
            result,
            (x1, y1),
            (x2, y2),
            (150, 150, 150),
            1
        )

        cv2.putText(
            result,
            detection["class"],
            (x1, max(y1 - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (150, 150, 150),
            1
        )

    for index, detection in enumerate(matching, start=1):

        x1, y1, x2, y2 = detection["box"]

        label = (
            f'{selected_object} #{index} '
            f'{detection["confidence"]:.2f}'
        )

        cv2.rectangle(
            result,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            4
        )

        cv2.putText(
            result,
            label,
            (x1, max(y1 - 12, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2
        )

    return result


# --------------------------------------------------
# SPATIAL RELATIONSHIP HELPER
# --------------------------------------------------

def get_spatial_relation(first, second, image_width, image_height):

    x1, y1, x2, y2 = first["box"]
    a1, b1, a2, b2 = second["box"]

    center1_x = (x1 + x2) / 2
    center1_y = (y1 + y2) / 2

    center2_x = (a1 + a2) / 2
    center2_y = (b1 + b2) / 2

    dx = center2_x - center1_x
    dy = center2_y - center1_y

    distance = math.sqrt(
        (dx / image_width) ** 2 +
        (dy / image_height) ** 2
    )

    if abs(dx) > abs(dy):

        if dx > 0:
            relation = "left of"
        else:
            relation = "right of"

    else:

        if dy > 0:
            relation = "above"
        else:
            relation = "below"

    return relation, distance


# --------------------------------------------------
# SPATIAL RELATIONSHIP ANALYSIS
# --------------------------------------------------

def analyze_spatial_relationships(
    detections,
    image_width,
    image_height
):

    relationships = []

    for i in range(len(detections)):

        for j in range(i + 1, len(detections)):

            first = detections[i]
            second = detections[j]

            relation, distance = get_spatial_relation(
                first,
                second,
                image_width,
                image_height
            )

            direction = (
                f'{first["class"]} is {relation} '
                f'{second["class"]}'
            )

            if distance < 0.22:
                direction += " and relatively near it"

            relationships.append(direction)

    return relationships


# --------------------------------------------------
# NEW FEATURE: CREATE VISUAL SCENE GRAPH
# --------------------------------------------------

def create_scene_graph(
    detections,
    image_width,
    image_height
):

    canvas_width = 1100
    canvas_height = 800

    graph_image = Image.new(
        "RGB",
        (canvas_width, canvas_height),
        "#F7F9FC"
    )

    draw = ImageDraw.Draw(graph_image)

    draw.text(
        (30, 20),
        "INDOOR SCENE GRAPH",
        fill="#17202A"
    )

    draw.text(
        (30, 48),
        "Nodes represent detected object instances; "
        "edges show estimated spatial relationships.",
        fill="#566573"
    )

    if not detections:

        draw.text(
            (350, 350),
            "No detected objects available",
            fill="#7B241C"
        )

        return graph_image, 0, 0

    # Limit the graph to keep it readable
    graph_detections = detections[:12]
    node_count = len(graph_detections)

    center_x = canvas_width // 2
    center_y = 425

    radius_x = 380
    radius_y = 270

    positions = []

    # Give each object a unique instance label
    instance_counts = Counter()
    node_labels = []

    for detection in graph_detections:

        instance_counts[detection["class"]] += 1

        label = (
            f'{detection["class"]} '
            f'#{instance_counts[detection["class"]]}'
        )

        node_labels.append(label)

    # Arrange nodes around a circle
    for index in range(node_count):

        angle = (
            -math.pi / 2 +
            (2 * math.pi * index / node_count)
        )

        x = center_x + int(radius_x * math.cos(angle))
        y = center_y + int(radius_y * math.sin(angle))

        positions.append((x, y))

    # Find nearest-neighbour relationships
    edges = set()

    for i in range(node_count):

        nearest_index = None
        nearest_distance = float("inf")

        for j in range(node_count):

            if i == j:
                continue

            relation, distance = get_spatial_relation(
                graph_detections[i],
                graph_detections[j],
                image_width,
                image_height
            )

            if distance < nearest_distance:
                nearest_distance = distance
                nearest_index = j

        if nearest_index is not None:

            edge = tuple(sorted((i, nearest_index)))
            edges.add(edge)

    # Draw connections before nodes
    for i, j in sorted(edges):

        x1, y1 = positions[i]
        x2, y2 = positions[j]

        draw.line(
            (x1, y1, x2, y2),
            fill="#85929E",
            width=3
        )

        relation, distance = get_spatial_relation(
            graph_detections[i],
            graph_detections[j],
            image_width,
            image_height
        )

        label = relation

        midpoint_x = (x1 + x2) // 2
        midpoint_y = (y1 + y2) // 2

        text_box = draw.textbbox(
            (midpoint_x, midpoint_y),
            label
        )

        padding = 4

        draw.rectangle(
            (
                text_box[0] - padding,
                text_box[1] - padding,
                text_box[2] + padding,
                text_box[3] + padding
            ),
            fill="#FFFFFF"
        )

        draw.text(
            (midpoint_x, midpoint_y),
            label,
            fill="#34495E"
        )

    # Draw nodes
    node_width = 150
    node_height = 54

    for index, detection in enumerate(graph_detections):

        x, y = positions[index]

        rectangle = (
            x - node_width // 2,
            y - node_height // 2,
            x + node_width // 2,
            y + node_height // 2
        )

        draw.rounded_rectangle(
            rectangle,
            radius=12,
            fill="#D6EAF8",
            outline="#2874A6",
            width=3
        )

        label = node_labels[index]

        text_box = draw.textbbox((0, 0), label)
        text_width = text_box[2] - text_box[0]
        text_height = text_box[3] - text_box[1]

        text_x = x - text_width // 2
        text_y = y - text_height // 2

        draw.text(
            (text_x, text_y),
            label,
            fill="#154360"
        )

    draw.text(
        (30, 750),
        f"Objects displayed: {node_count} / {len(detections)}",
        fill="#17202A"
    )

    draw.text(
        (400, 750),
        f"Connections: {len(edges)}",
        fill="#17202A"
    )

    return graph_image, node_count, len(edges)


# --------------------------------------------------
# CREATE 2D ROOM LAYOUT
# --------------------------------------------------

def create_2d_layout(detections, image_width, image_height):

    canvas_width = 900
    canvas_height = 650
    margin = 55

    layout = Image.new(
        "RGB",
        (canvas_width, canvas_height),
        "#F4F6F9"
    )

    draw = ImageDraw.Draw(layout)

    left = margin
    top = margin
    right = canvas_width - margin
    bottom = canvas_height - margin

    draw.rectangle(
        (left, top, right, bottom),
        outline="#34495E",
        width=3
    )

    for x in range(left + 50, right, 50):
        draw.line(
            (x, top, x, bottom),
            fill="#DCE2E8",
            width=1
        )

    for y in range(top + 50, bottom, 50):
        draw.line(
            (left, y, right, y),
            fill="#DCE2E8",
            width=1
        )

    draw.text(
        (margin, 15),
        "2D ROOM LAYOUT - IMAGE-SPACE VIEW",
        fill="#17202A"
    )

    scale_x = (right - left) / image_width
    scale_y = (bottom - top) / image_height

    for index, detection in enumerate(detections):

        x1, y1, x2, y2 = detection["box"]

        map_x1 = left + int(x1 * scale_x)
        map_y1 = top + int(y1 * scale_y)
        map_x2 = left + int(x2 * scale_x)
        map_y2 = top + int(y2 * scale_y)

        color = (
            40 + (index * 47) % 180,
            90 + (index * 67) % 150,
            130 + (index * 37) % 120
        )

        draw.rectangle(
            (map_x1, map_y1, map_x2, map_y2),
            outline=color,
            width=3
        )

        draw.text(
            (map_x1 + 3, max(top, map_y1 - 17)),
            detection["class"],
            fill="#17202A"
        )

        center_x = (map_x1 + map_x2) // 2
        center_y = (map_y1 + map_y2) // 2

        radius = 5

        draw.ellipse(
            (
                center_x - radius,
                center_y - radius,
                center_x + radius,
                center_y + radius
            ),
            fill=color
        )

    return layout


# --------------------------------------------------
# ROOM TYPE CLASSIFICATION
# --------------------------------------------------

def classify_room(detections):

    room_objects = {
        "Bedroom": {
            "bed": 5,
            "teddy bear": 1
        },
        "Living Room": {
            "couch": 5,
            "tv": 3,
            "remote": 1,
            "potted plant": 1
        },
        "Kitchen": {
            "refrigerator": 5,
            "microwave": 3,
            "oven": 3,
            "toaster": 2,
            "sink": 2
        },
        "Bathroom": {
            "toilet": 5,
            "sink": 2
        },
        "Dining Room": {
            "dining table": 5,
            "chair": 2,
            "bowl": 1
        },
        "Office": {
            "laptop": 4,
            "keyboard": 3,
            "mouse": 2,
            "book": 1
        }
    }

    detected_objects = Counter(
        item["class"] for item in detections
    )

    scores = {}

    for room, objects in room_objects.items():

        score = 0

        for object_name, weight in objects.items():
            score += detected_objects[object_name] * weight

        scores[room] = score

    best_room = max(scores, key=scores.get)

    if scores[best_room] == 0:
        return "Unknown / Mixed Room", scores

    return best_room, scores


# --------------------------------------------------
# AUTOMATED ROOM DESCRIPTION
# --------------------------------------------------

def generate_scene_description(
    detections,
    predicted_room,
    relationships
):

    if not detections:
        return "No objects were detected in this image."

    counts = Counter(
        item["class"] for item in detections
    )

    object_names = [
        f"{count} {name}"
        for name, count in counts.items()
    ]

    object_summary = ", ".join(object_names)

    description = (
        f"The uploaded image is estimated to show a "
        f"{predicted_room.lower()}. "
        f"The system detected {len(detections)} objects "
        f"across {len(counts)} different categories. "
        f"The detected objects include: {object_summary}."
    )

    if relationships:

        description += (
            " Spatial analysis identified "
            f"{len(relationships)} relationships between objects. "
        )

        description += " Examples include: "
        description += "; ".join(relationships[:3]) + "."

    else:

        description += (
            " There were not enough detected objects "
            "to establish spatial relationships."
        )

    return description


# --------------------------------------------------
# GENERATE DOWNLOADABLE TEXT REPORT
# --------------------------------------------------

def generate_analysis_report(
    predicted_room,
    detections,
    room_scores,
    relationships,
    description
):

    report = []

    report.append("AI INDOOR SCENE UNDERSTANDING")
    report.append("=" * 45)
    report.append("ROOM ANALYSIS REPORT")
    report.append("=" * 45)

    report.append("")
    report.append("1. ESTIMATED ROOM TYPE")
    report.append(predicted_room)

    report.append("")
    report.append("2. AUTOMATED SCENE DESCRIPTION")
    report.append(description)

    report.append("")
    report.append("3. DETECTED OBJECTS")

    counts = Counter(
        item["class"] for item in detections
    )

    for name, count in counts.items():
        report.append(f"{name.title()}: {count}")

    report.append("")
    report.append("4. DETECTION DETAILS")

    for index, item in enumerate(detections, start=1):

        report.append(
            f"{index}. {item['class']} | "
            f"Confidence: {item['confidence']:.3f} | "
            f"Box: {item['box']}"
        )

    report.append("")
    report.append("5. ROOM CLASSIFICATION SCORES")

    for room, score in sorted(
        room_scores.items(),
        key=lambda item: item[1],
        reverse=True
    ):

        report.append(f"{room}: {score} points")

    report.append("")
    report.append("6. SPATIAL RELATIONSHIPS")

    if relationships:

        for relationship in relationships:
            report.append("- " + relationship)

    else:

        report.append("No relationships available.")

    report.append("")
    report.append("7. PROJECT NOTES")

    report.append(
        "Object detection uses a pretrained YOLOv8 Nano ONNX model."
    )

    report.append(
        "Room classification uses weighted object evidence."
    )

    report.append(
        "Spatial relationships are estimated from image positions."
    )

    report.append(
        "The 2D layout is an image-space visualization, "
        "not a measured physical floor plan."
    )

    report.append(
        "The scene graph displays selected nearest-neighbour "
        "spatial relationships between detected object instances."
    )

    report.append(
        "The 3D-style view is an illustrative projection from 2D detections, "
        "not a measured 3D reconstruction."
    )

    report.append(
        "Room comparison compares detected object-category counts "
        "and rule-based room estimates."
    )

    report.append(
        "Evaluation metrics require manually verified ground-truth counts "
        "and are count-based, not bounding-box IoU or mAP."
    )

    report.append("")
    report.append("End of Report")

    return "\n".join(report)




# --------------------------------------------------
# NEW FEATURE: ESTIMATED 3D SCENE VISUALIZATION
# --------------------------------------------------

def create_estimated_3d_scene(detections, image_width, image_height):
    """
    Creates an illustrative 3D-style view from 2D image detections.
    Depth is a visual proxy derived from bounding-box size, not measured depth.
    """
    canvas = Image.new("RGB", (1000, 700), "#F5F7FA")
    draw = ImageDraw.Draw(canvas)

    draw.text((30, 20), "ESTIMATED 3D-STYLE SCENE VIEW", fill="#17202A")
    draw.text(
        (30, 48),
        "Illustrative projection from 2D detections; depth is not physically measured.",
        fill="#566573"
    )

    if not detections:
        draw.text((350, 330), "No detected objects to visualize", fill="#7B241C")
        return canvas

    # Draw a simple isometric room frame.
    floor = [(180, 560), (650, 560), (850, 440), (380, 440)]
    back_wall = [(380, 440), (850, 440), (850, 150), (380, 150)]
    side_wall = [(180, 560), (380, 440), (380, 150), (180, 270)]

    draw.polygon(back_wall, fill="#EAF0F6", outline="#9AA7B2")
    draw.polygon(side_wall, fill="#DCE6EF", outline="#9AA7B2")
    draw.polygon(floor, fill="#EEF2E6", outline="#9AA7B2")

    # Floor grid for visual reference only.
    for step in range(1, 7):
        t = step / 7
        x1 = int(180 + (380 - 180) * t)
        y1 = int(560 + (440 - 560) * t)
        x2 = int(650 + (850 - 650) * t)
        y2 = int(560 + (440 - 560) * t)
        draw.line((x1, y1, x2, y2), fill="#D2DCCB", width=1)

    for step in range(1, 6):
        t = step / 6
        x1 = int(180 + (650 - 180) * t)
        y1 = int(560 + (560 - 560) * t)
        x2 = int(380 + (850 - 380) * t)
        y2 = int(440 + (440 - 440) * t)
        draw.line((x1, y1, x2, y2), fill="#D2DCCB", width=1)

    palette = ["#2874A6", "#239B56", "#AF7AC5", "#D68910",
               "#17A589", "#CB4335", "#5D6D7E", "#B03A2E"]

    for index, item in enumerate(detections[:18]):
        x1, y1, x2, y2 = item["box"]
        cx = ((x1 + x2) / 2) / max(image_width, 1)
        cy = ((y1 + y2) / 2) / max(image_height, 1)
        box_area = max(1, (x2 - x1) * (y2 - y1))
        area_ratio = box_area / max(1, image_width * image_height)

        # Map image position to the illustrative floor plane.
        px = int(180 + cx * 470 + (1 - cy) * 200)
        py = int(560 - cy * 120 - cx * 120)

        # Larger image boxes are drawn as larger/taller visual blocks.
        size = int(22 + min(55, math.sqrt(area_ratio) * 260))
        height = int(size * 0.85)
        color = palette[index % len(palette)]

        left = px - size // 2
        right = px + size // 2
        top = py - height
        bottom = py

        # Simple cuboid projection.
        dx = max(8, size // 3)
        dy = max(6, size // 4)
        front = [(left, top), (right, top), (right, bottom), (left, bottom)]
        side = [(right, top), (right + dx, top - dy),
                (right + dx, bottom - dy), (right, bottom)]
        top_face = [(left, top), (left + dx, top - dy),
                    (right + dx, top - dy), (right, top)]

        draw.polygon(side, fill="#AAB7B8", outline=color)
        draw.polygon(top_face, fill="#D5DBDB", outline=color)
        draw.polygon(front, fill=color, outline="#1B2631")

        label = f'{item["class"]} ({item["confidence"]:.2f})'
        draw.text((left - 5, bottom + 4), label, fill="#17202A")

    draw.text(
        (30, 650),
        f"Showing up to 18 of {len(detections)} detected instances",
        fill="#17202A"
    )
    return canvas


# --------------------------------------------------
# NEW FEATURE: COUNT-BASED MANUAL MODEL EVALUATION
# --------------------------------------------------

def parse_ground_truth_counts(text):
    """
    Expected format, one class per line:
    chair: 2
    bed: 1
    """
    counts = Counter()
    errors = []

    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        if ":" not in line:
            errors.append(f"Line {line_number}: use format object: count")
            continue

        name, value = line.rsplit(":", 1)
        name = name.strip().lower()
        try:
            count = int(value.strip())
        except ValueError:
            errors.append(f"Line {line_number}: count must be a whole number")
            continue

        if not name or count < 0:
            errors.append(f"Line {line_number}: enter a valid class and non-negative count")
            continue
        counts[name] += count

    return counts, errors


def calculate_count_metrics(predicted_counts, actual_counts):
    classes = sorted(set(predicted_counts) | set(actual_counts))
    rows = []
    total_tp = total_fp = total_fn = 0

    for name in classes:
        predicted = int(predicted_counts.get(name, 0))
        actual = int(actual_counts.get(name, 0))
        tp = min(predicted, actual)
        fp = max(0, predicted - actual)
        fn = max(0, actual - predicted)

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) else 0.0
        )

        total_tp += tp
        total_fp += fp
        total_fn += fn

        rows.append({
            "Class": name,
            "Predicted count": predicted,
            "Ground-truth count": actual,
            "Matched count (TP)": tp,
            "Extra predictions (FP)": fp,
            "Missed objects (FN)": fn,
            "Precision": round(precision, 3),
            "Recall": round(recall, 3),
            "F1-score": round(f1, 3)
        })

    micro_precision = (
        total_tp / (total_tp + total_fp)
        if (total_tp + total_fp) else 0.0
    )
    micro_recall = (
        total_tp / (total_tp + total_fn)
        if (total_tp + total_fn) else 0.0
    )
    micro_f1 = (
        2 * micro_precision * micro_recall /
        (micro_precision + micro_recall)
        if (micro_precision + micro_recall) else 0.0
    )

    summary = {
        "TP": total_tp,
        "FP": total_fp,
        "FN": total_fn,
        "Precision": micro_precision,
        "Recall": micro_recall,
        "F1-score": micro_f1
    }
    return rows, summary




# --------------------------------------------------
# NLP-STYLE SCENE QUESTION ANSWERING
# --------------------------------------------------

def answer_scene_question(question, detections, predicted_room, relationships, image_width, image_height):
    """
    A lightweight, rule-based NLP assistant. Answers only from the
    current image's object detections and estimated spatial information.
    """
    q = re.sub(r"\s+", " ", question.lower()).strip()
    counts = Counter(item["class"] for item in detections)

    if not q:
        return "Please enter or speak a question about the analyzed room."

    if any(term in q for term in ["room type", "which room", "what room", "room is this"]):
        return (
            f"The estimated room type is {predicted_room}. "
            "This estimate is based on weighted object detections, not a trained room classifier."
        )

    if any(term in q for term in ["how many", "count", "number of"]):
        matched_class = next(
            (name for name in sorted(counts, key=len, reverse=True) if name in q),
            None
        )
        if matched_class:
            return f"I detected {counts[matched_class]} {matched_class} object(s)."
        return f"I detected {len(detections)} objects across {len(counts)} categories."

    if any(term in q for term in ["what objects", "which objects", "detected objects", "what do you see", "list objects"]):
        if not counts:
            return "No objects were detected in the current image."
        summary = ", ".join(
            f"{name}: {count}" for name, count in sorted(counts.items())
        )
        return f"The detected objects are: {summary}."

    if any(term in q for term in ["where", "location", "find", "position"]):
        matched_class = next(
            (name for name in sorted(counts, key=len, reverse=True) if name in q),
            None
        )
        if not matched_class:
            return "Please mention an object category, such as chair, bed, or laptop."
        matches = [item for item in detections if item["class"] == matched_class]
        positions = []
        # Locations are approximate regions in the image, not physical room coordinates.
        for item in matches:
            x1, y1, x2, y2 = item["box"]
            cx = (x1 + x2) / 2 / max(image_width, 1)
            cy = (y1 + y2) / 2 / max(image_height, 1)
            horizontal = "left" if cx < 0.38 else "right" if cx > 0.62 else "center"
            vertical = "upper" if cy < 0.38 else "lower" if cy > 0.62 else "middle"
            positions.append(f"{vertical}-{horizontal}")
        return (
            f"I found {len(matches)} {matched_class} object(s), approximately in "
            f"these image regions: {', '.join(positions)}. These are image locations, "
            "not measured physical coordinates."
        )

    if any(term in q for term in ["relationship", "near", "beside", "next to", "spatial"]):
        if relationships:
            return "The estimated spatial relationships include: " + "; ".join(relationships[:5]) + "."
        return "There are not enough detected objects to report spatial relationships."

    if any(term in q for term in ["describe", "summary", "tell me about", "explain this room"]):
        if not detections:
            return "No objects were detected, so I cannot describe this image from detections."
        summary = ", ".join(f"{count} {name}" for name, count in counts.items())
        return (
            f"This image is estimated to show a {predicted_room.lower()}. "
            f"I detected {len(detections)} objects in {len(counts)} categories: {summary}."
        )

    return (
        "I can answer questions about detected objects, object counts, approximate "
        "image locations, spatial relationships, and the estimated room type."
    )


def transcribe_voice_question(audio_bytes):
    """Convert an uploaded audio recording to text using Google's speech service."""
    import speech_recognition as sr

    recognizer = sr.Recognizer()
    with sr.AudioFile(io.BytesIO(audio_bytes)) as audio_source:
        audio_data = recognizer.record(audio_source)
    return recognizer.recognize_google(audio_data)


def make_speech_audio(text_to_speak):
    """Create optional local text-to-speech audio using pyttsx3."""
    import pyttsx3

    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
            temp_path = temp_file.name

        engine = pyttsx3.init()
        engine.setProperty("rate", 165)
        engine.save_to_file(text_to_speak, temp_path)
        engine.runAndWait()
        engine.stop()

        with open(temp_path, "rb") as audio_file:
            return audio_file.read()
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


# --------------------------------------------------
# MAIN APPLICATION
# --------------------------------------------------

# Select an image source. Both widgets return a file-like object, so the
# downstream analysis pipeline can use the same `uploaded_file` variable.
image_source = st.radio(
    "Choose image source",
    options=["Upload Image", "Take Photo with Webcam"],
    horizontal=True,
    help="Upload an existing room photo or capture a still image using your camera."
)

uploaded_file = None

if image_source == "Upload Image":
    uploaded_file = st.file_uploader(
        "Upload an indoor room image",
        type=["jpg", "jpeg", "png"],
        key="primary_room_upload"
    )
else:
    uploaded_file = st.camera_input(
        "Take a photo of your indoor room",
        help="Allow camera access in your browser when prompted. This captures a still photo, not continuous video."
    )

confidence_threshold = st.slider(
    "Detection Confidence",
    min_value=0.10,
    max_value=0.90,
    value=0.40,
    step=0.05
)

if uploaded_file is not None:

    image_bytes = uploaded_file.getvalue()
    current_image_hash = hashlib.md5(image_bytes).hexdigest()

    pil_image = Image.open(uploaded_file).convert("RGB")
    image = np.array(pil_image)

    image_height, image_width = image.shape[:2]

    st.subheader("Input Room Image")
    st.caption(
        "Source: webcam capture" if image_source == "Take Photo with Webcam"
        else "Source: uploaded image"
    )
    st.image(pil_image, use_container_width=True)

    # Clear previous results when image changes
    if (
        st.session_state.get("analysis_image_hash")
        != current_image_hash
    ):

        st.session_state.pop("analysis_results", None)
        st.session_state.pop("evaluation_results", None)
        st.session_state.pop("room_comparison_results", None)

    if st.button("Analyze Room", type="primary"):

        with st.spinner("Analyzing indoor scene..."):

            session = load_model()

            detections = detect_objects(
                image,
                session,
                confidence_threshold
            )

            predicted_room, room_scores = classify_room(
                detections
            )

            relationships = analyze_spatial_relationships(
                detections,
                image_width,
                image_height
            )

            scene_description = generate_scene_description(
                detections,
                predicted_room,
                relationships
            )

            report_content = generate_analysis_report(
                predicted_room,
                detections,
                room_scores,
                relationships,
                scene_description
            )

            st.session_state.analysis_results = {
                "detections": detections,
                "predicted_room": predicted_room,
                "room_scores": room_scores,
                "relationships": relationships,
                "scene_description": scene_description,
                "report_content": report_content,
                "image": image.copy(),
                "image_width": image_width,
                "image_height": image_height
            }

            st.session_state.analysis_image_hash = current_image_hash

        st.success("Room analysis completed!")

    # Display saved analysis
    if (
        st.session_state.get("analysis_image_hash")
        == current_image_hash
        and "analysis_results" in st.session_state
    ):

        results = st.session_state.analysis_results

        detections = results["detections"]
        predicted_room = results["predicted_room"]
        room_scores = results["room_scores"]
        relationships = results["relationships"]
        scene_description = results["scene_description"]
        report_content = results["report_content"]

        image = results["image"]
        image_width = results["image_width"]
        image_height = results["image_height"]

        # ------------------------------------------
        # 1. OBJECT DETECTION
        # ------------------------------------------

        st.header("1. Object Detection")

        if not detections:

            st.warning(
                "No objects detected. Try another image "
                "or lower the confidence threshold."
            )

        else:

            result_image = draw_detections(
                image,
                detections
            )

            st.image(
                result_image,
                caption="Detected Objects",
                use_container_width=True
            )

            st.subheader("Object Summary")

            counts = Counter(
                detection["class"]
                for detection in detections
            )

            col1, col2 = st.columns(2)

            col1.metric("Total Objects", len(detections))
            col2.metric("Unique Categories", len(counts))

            for name, count in counts.items():
                st.write(f"**{name.title()}:** {count}")

            st.subheader("Detailed Detections")

            table_data = []

            for detection in detections:

                table_data.append({
                    "Object": detection["class"],
                    "Confidence": round(
                        detection["confidence"], 3
                    ),
                    "Bounding Box": str(detection["box"])
                })

            st.dataframe(
                table_data,
                use_container_width=True
            )

            # Download machine-readable detection results.
            import csv
            import io

            csv_buffer = io.StringIO()
            csv_writer = csv.DictWriter(
                csv_buffer,
                fieldnames=["Object", "Confidence", "X1", "Y1", "X2", "Y2"]
            )
            csv_writer.writeheader()
            for item in detections:
                x1, y1, x2, y2 = item["box"]
                csv_writer.writerow({
                    "Object": item["class"],
                    "Confidence": round(float(item["confidence"]), 5),
                    "X1": x1, "Y1": y1, "X2": x2, "Y2": y2
                })

            export_col1, export_col2 = st.columns(2)
            export_col1.download_button(
                "Download detections (CSV)",
                data=csv_buffer.getvalue(),
                file_name="indoor_scene_detections.csv",
                mime="text/csv",
                key="download_detection_csv"
            )

            annotated_rgb = cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB)
            annotated_buffer = io.BytesIO()
            Image.fromarray(annotated_rgb).save(annotated_buffer, format="PNG")
            export_col2.download_button(
                "Download annotated image (PNG)",
                data=annotated_buffer.getvalue(),
                file_name="annotated_indoor_scene.png",
                mime="image/png",
                key="download_annotated_image"
            )

            # --------------------------------------
            # 2. INTERACTIVE OBJECT SEARCH
            # --------------------------------------

            st.header("2. Interactive Object Search")

            st.write(
                "Select an object category to highlight "
                "its detected locations in the image."
            )

            available_objects = sorted(counts.keys())

            selected_object = st.selectbox(
                "Search for an object",
                options=available_objects,
                key="object_search_selection"
            )

            matching_detections = [
                item for item in detections
                if item["class"] == selected_object
            ]

            search_col1, search_col2 = st.columns(2)

            search_col1.metric(
                "Selected Object",
                selected_object.title()
            )

            search_col2.metric(
                "Matching Objects",
                len(matching_detections)
            )

            highlighted_image = draw_object_search(
                image,
                detections,
                selected_object
            )

            st.image(
                highlighted_image,
                caption=f"Highlighted: {selected_object.title()}",
                use_container_width=True
            )

            selected_table = []

            for index, item in enumerate(
                matching_detections,
                start=1
            ):

                selected_table.append({
                    "Instance": index,
                    "Object": item["class"],
                    "Confidence": round(item["confidence"], 3),
                    "Bounding Box": str(item["box"])
                })

            st.subheader("Selected Object Details")

            st.dataframe(
                selected_table,
                use_container_width=True
            )

            # --------------------------------------
            # 3. ROOM TYPE CLASSIFICATION
            # --------------------------------------

            st.header("3. Room Type Classification")

            st.metric(
                "Estimated Room Type",
                predicted_room
            )

            st.write("Room classification evidence:")

            for room, score in sorted(
                room_scores.items(),
                key=lambda item: item[1],
                reverse=True
            ):

                st.write(f"**{room}:** {score} points")

            st.caption(
                "This estimate uses weighted object evidence. "
                "Scores are not probabilities or model confidence."
            )

            # --------------------------------------
            # 4. SPATIAL RELATIONSHIPS
            # --------------------------------------

            st.header("4. Spatial Relationship Analysis")

            if relationships:

                for relationship in relationships:
                    st.write("• " + relationship)

            else:

                st.info(
                    "At least two detected objects are needed "
                    "to analyze spatial relationships."
                )

            # --------------------------------------
            # 5. VISUAL SCENE GRAPH
            # --------------------------------------

            st.header("5. Visual Scene Graph")

            st.write(
                "This graph represents detected object instances "
                "as nodes and estimated spatial relationships "
                "as connecting edges."
            )

            if len(detections) >= 2:

                graph_image, node_count, edge_count = create_scene_graph(
                    detections,
                    image_width,
                    image_height
                )

                graph_col1, graph_col2 = st.columns(2)

                graph_col1.metric(
                    "Objects in Graph",
                    f"{node_count} / {len(detections)}"
                )

                graph_col2.metric(
                    "Connections",
                    edge_count
                )

                st.image(
                    graph_image,
                    caption="Visual Indoor Scene Graph",
                    use_container_width=True
                )

                st.caption(
                    "For readability, the graph displays at most "
                    "12 detected object instances. Each object is "
                    "connected to its nearest detected neighbour. "
                    "Relationships are estimated from 2D image coordinates."
                )

            else:

                st.info(
                    "At least two detected objects are needed "
                    "to create a scene graph."
                )

            # --------------------------------------
            # ------------------------------------------
            # 6. ESTIMATED 3D SCENE VISUALIZATION
            # ------------------------------------------

            st.header("6. Estimated 3D Scene Visualization")
            st.write(
                "A 3D-style illustration places detected objects in a "
                "simplified room view using their 2D image positions."
            )

            scene_3d = create_estimated_3d_scene(
                detections,
                image_width,
                image_height
            )
            st.image(
                scene_3d,
                caption="Illustrative 3D-style object arrangement",
                use_container_width=True
            )
            st.caption(
                "Important limitation: this is not true 3D reconstruction. "
                "The app has no depth sensor or camera calibration. Object "
                "depth and size are visual estimates derived from 2D boxes."
            )

            # ------------------------------------------
            # 7. ROOM COMPARISON
            # ------------------------------------------

            st.header("7. Room Comparison")
            st.write(
                "Upload a second room image to compare detected object "
                "categories, object counts, and estimated room types."
            )

            comparison_file = st.file_uploader(
                "Upload a second room image",
                type=["jpg", "jpeg", "png"],
                key="comparison_room_upload"
            )

            if comparison_file is not None:
                comparison_pil = Image.open(comparison_file).convert("RGB")
                comparison_image = np.array(comparison_pil)

                compare_col1, compare_col2 = st.columns(2)
                with compare_col1:
                    st.image(
                        Image.fromarray(image),
                        caption="Room A — analyzed image",
                        use_container_width=True
                    )
                with compare_col2:
                    st.image(
                        comparison_pil,
                        caption="Room B — comparison image",
                        use_container_width=True
                    )

                if st.button("Compare Both Rooms", key="run_room_comparison"):
                    with st.spinner("Analyzing the second room..."):
                        comparison_detections = detect_objects(
                            comparison_image,
                            load_model(),
                            confidence_threshold
                        )
                        comparison_room, comparison_scores = classify_room(
                            comparison_detections
                        )

                    st.session_state["room_comparison_results"] = {
                        "detections": comparison_detections,
                        "room": comparison_room,
                        "counts": dict(Counter(
                            item["class"] for item in comparison_detections
                        )),
                        "image_hash": hashlib.md5(
                            comparison_file.getvalue()
                        ).hexdigest()
                    }

                comparison_results = st.session_state.get(
                    "room_comparison_results"
                )
                if comparison_results:
                    active_hash = hashlib.md5(
                        comparison_file.getvalue()
                    ).hexdigest()

                    if comparison_results.get("image_hash") == active_hash:
                        counts_a = Counter(
                            item["class"] for item in detections
                        )
                        counts_b = Counter(comparison_results["counts"])
                        all_classes = sorted(set(counts_a) | set(counts_b))

                        st.subheader("Comparison Results")
                        result_col1, result_col2 = st.columns(2)
                        result_col1.metric(
                            "Room A estimate",
                            predicted_room,
                            f'{len(detections)} detected objects'
                        )
                        result_col2.metric(
                            "Room B estimate",
                            comparison_results["room"],
                            f'{len(comparison_results["detections"])} detected objects'
                        )

                        comparison_table = []
                        for object_name in all_classes:
                            comparison_table.append({
                                "Object category": object_name.title(),
                                "Room A count": counts_a[object_name],
                                "Room B count": counts_b[object_name],
                                "Difference (B - A)": (
                                    counts_b[object_name] - counts_a[object_name]
                                )
                            })

                        st.dataframe(
                            comparison_table,
                            use_container_width=True
                        )
                        st.caption(
                            "Room labels are rule-based estimates. "
                            "Differences reflect model detections, not a "
                            "human-verified inventory."
                        )
                    else:
                        st.info("Click Compare Both Rooms to analyze this new image.")

            # ------------------------------------------
            # 8. MANUAL MODEL EVALUATION
            # ------------------------------------------

            st.header("8. Model Evaluation")
            st.write(
                "Enter the actual object counts you manually verified in "
                "the currently analyzed image. The app compares these "
                "counts with the model's predictions."
            )
            st.caption(
                "Use one object category per line, for example: "
                "chair: 2, bed: 1, laptop: 1. Only include objects that "
                "are visibly present in the image."
            )

            ground_truth_text = st.text_area(
                "Manually verified ground-truth object counts",
                placeholder="chair: 2\nbed: 1\nlaptop: 1",
                height=130,
                key="ground_truth_counts_input"
            )

            if st.button("Calculate Evaluation Metrics", key="evaluate_model"):
                actual_counts, parse_errors = parse_ground_truth_counts(
                    ground_truth_text
                )

                if parse_errors:
                    for error in parse_errors:
                        st.error(error)
                elif not actual_counts:
                    st.warning(
                        "Enter at least one verified object count before evaluation."
                    )
                else:
                    predicted_counts = Counter(
                        item["class"] for item in detections
                    )
                    metric_rows, metric_summary = calculate_count_metrics(
                        predicted_counts,
                        actual_counts
                    )
                    st.session_state["evaluation_results"] = {
                        "rows": metric_rows,
                        "summary": metric_summary,
                        "ground_truth": dict(actual_counts),
                        "predicted": dict(predicted_counts)
                    }

            evaluation_results = st.session_state.get("evaluation_results")
            if evaluation_results:
                st.subheader("Evaluation Results")
                summary = evaluation_results["summary"]
                metric_col1, metric_col2, metric_col3 = st.columns(3)
                metric_col1.metric(
                    "Micro Precision",
                    f'{summary["Precision"]:.1%}'
                )
                metric_col2.metric(
                    "Micro Recall",
                    f'{summary["Recall"]:.1%}'
                )
                metric_col3.metric(
                    "Micro F1-score",
                    f'{summary["F1-score"]:.1%}'
                )

                st.write(
                    f'TP: **{summary["TP"]}** · '
                    f'FP: **{summary["FP"]}** · '
                    f'FN: **{summary["FN"]}**'
                )
                st.dataframe(
                    evaluation_results["rows"],
                    use_container_width=True
                )
                st.caption(
                    "These are count-based class metrics using manually "
                    "entered counts. They do not measure bounding-box IoU, "
                    "mAP, or localization accuracy. Evaluate multiple "
                    "labelled images for a more meaningful dataset result."
                )

            # 9. AUTOMATED SCENE DESCRIPTION
            # --------------------------------------

            st.header("9. Automated Room Description")

            st.write(scene_description)

            # --------------------------------------
            # DOWNLOAD ANALYSIS REPORT
            # --------------------------------------

            st.subheader("Download Room Analysis Report")

            st.download_button(
                label="Download Analysis Report",
                data=report_content,
                file_name="room_analysis_report.txt",
                mime="text/plain"
            )

            # --------------------------------------
            # 10. 2D ROOM LAYOUT
            # --------------------------------------

            st.header("10. 2D Room Layout")

            st.write(
                "This visualization maps detected object "
                "bounding boxes into a simplified 2D image-space layout."
            )

            layout_image = create_2d_layout(
                detections,
                image_width,
                image_height
            )

            st.image(
                layout_image,
                caption="2D Object Layout Map",
                use_container_width=True
            )



            # ------------------------------------------
            # 11. NLP + VOICE SCENE ASSISTANT
            # ------------------------------------------

            st.header("11. NLP + Voice Scene Assistant")
            st.write(
                "Ask questions about the current image using text or a voice recording. "
                "Answers are grounded in this app's object detections and estimated relationships."
            )
            st.caption(
                "The question interpreter is lightweight rule-based NLP, not a large language model. "
                "Voice transcription uses an online speech-recognition service."
            )

            if "scene_assistant_answer" not in st.session_state:
                st.session_state["scene_assistant_answer"] = ""
            if "scene_assistant_question" not in st.session_state:
                st.session_state["scene_assistant_question"] = ""

            typed_question = st.text_input(
                "Type a question about this room",
                placeholder="Example: How many chairs are detected?",
                key="scene_assistant_typed_question"
            )

            if st.button("Ask Scene Assistant", key="ask_scene_assistant"):
                st.session_state["scene_assistant_question"] = typed_question
                st.session_state["scene_assistant_answer"] = answer_scene_question(
                    typed_question, detections, predicted_room, relationships,
                    image_width, image_height
                )

            st.markdown("**Voice question**")
            if hasattr(st, "audio_input"):
                voice_recording = st.audio_input(
                    "Record your question",
                    key="scene_assistant_audio"
                )
                if st.button("Transcribe and answer", key="process_scene_voice"):
                    if voice_recording is None:
                        st.warning("Please record a question first.")
                    else:
                        try:
                            with st.spinner("Transcribing your question..."):
                                spoken_question = transcribe_voice_question(
                                    voice_recording.getvalue()
                                )
                            st.session_state["scene_assistant_question"] = spoken_question
                            st.session_state["scene_assistant_answer"] = answer_scene_question(
                                spoken_question, detections, predicted_room, relationships,
                                image_width, image_height
                            )
                        except ImportError:
                            st.error(
                                "Voice transcription package is missing. Install it with: "
                                "python -m pip install SpeechRecognition"
                            )
                        except Exception as error:
                            st.error(
                                "Voice transcription could not be completed. Check your "
                                "internet connection and audio recording, then try again. "
                                f"Details: {error}"
                            )
            else:
                st.info(
                    "Your Streamlit version does not support audio recording. "
                    "Update it with: python -m pip install --upgrade streamlit"
                )

            if st.session_state["scene_assistant_answer"]:
                st.markdown("**Question:** " + st.session_state["scene_assistant_question"])
                st.success(st.session_state["scene_assistant_answer"])

                if st.button("Read answer aloud", key="read_scene_answer"):
                    try:
                        with st.spinner("Preparing speech..."):
                            speech_bytes = make_speech_audio(
                                st.session_state["scene_assistant_answer"]
                            )
                        st.audio(speech_bytes, format="audio/wav")
                    except ImportError:
                        st.error(
                            "Text-to-speech package is missing. Install it with: "
                            "python -m pip install pyttsx3"
                        )
                    except Exception as error:
                        st.error(
                            "Text-to-speech is unavailable on this system. "
                            f"Details: {error}"
                        )

            # ------------------------------------------
            # 12. ASSISTANT CAPABILITIES / LIMITATIONS
            # ------------------------------------------

            st.header("12. Assistant Capabilities")
            st.markdown(
                "- Text questions about object categories and counts.\n"
                "- Voice-recorded questions converted into text.\n"
                "- Approximate image-region lookup for detected objects.\n"
                "- Spoken answers through local text-to-speech, when supported."
            )
        
else:

    st.info(
        "Upload a room image or choose Take Photo with Webcam to begin indoor scene analysis."
    )
