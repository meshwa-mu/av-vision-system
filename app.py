import tempfile
import cv2
import numpy as np
import streamlit as st
from vision import VisionSystem

st.set_page_config(page_title="AV Vision System", layout="wide")
st.title("🚗 Autonomous Vehicle Vision System")

st.sidebar.header("Settings")
use_lanes = st.sidebar.checkbox("Lane detection", True)
use_objs = st.sidebar.checkbox("Pedestrian / vehicle / sign detection", True)
use_seg = st.sidebar.checkbox("Road segmentation (slower)", True)
conf = st.sidebar.slider("Detection confidence", 0.1, 0.9, 0.4, 0.05)
focal = st.sidebar.number_input("Camera focal length (px)", 200.0, 3000.0, 1000.0, 50.0)
weights = st.sidebar.text_input("YOLO weights", "yolov8n.pt")
sign_w = st.sidebar.text_input("Custom traffic-sign weights (optional)", "")
skip = st.sidebar.slider("Process every Nth video frame", 1, 10, 2)


@st.cache_resource
def load(weights, sign_w, focal, seg):
    return VisionSystem(weights, sign_w or None, focal, seg)


vs = load(weights, sign_w, focal, use_seg)
vs.focal_px = focal

mode = st.radio("Input", ["Image", "Video"], horizontal=True)

if mode == "Image":
    f = st.file_uploader("Upload road image", type=["jpg", "jpeg", "png"])
    if f:
        img = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)
        out, s = vs.process(img, use_lanes, use_objs, use_seg, conf)
        c1, c2 = st.columns(2)
        c1.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Input")
        c2.image(cv2.cvtColor(out, cv2.COLOR_BGR2RGB), caption="Output")
        m = st.columns(4)
        m[0].metric("Pedestrians", s["pedestrian"])
        m[1].metric("Vehicles", s["vehicle"])
        m[2].metric("Signs/Lights", s["sign"])
        m[3].metric("Nearest (m)", f'{s["nearest"]:.1f}' if s["nearest"] else "-")
else:
    f = st.file_uploader("Upload dashcam video", type=["mp4", "avi", "mov"])
    if f and st.button("Run"):
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tmp.write(f.read())
        cap = cv2.VideoCapture(tmp.name)
        frame_box, stat_box, i = st.empty(), st.empty(), 0
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            i += 1
            if i % skip:
                continue
            frame = cv2.resize(frame, (960, int(frame.shape[0] * 960 / frame.shape[1])))
            out, s = vs.process(frame, use_lanes, use_objs, use_seg, conf)
            frame_box.image(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
            stat_box.write(f'Pedestrians: {s["pedestrian"]} | Vehicles: {s["vehicle"]} | '
                           f'Signs: {s["sign"]} | Nearest: {s["nearest"] and round(s["nearest"], 1)} m')
        cap.release()
