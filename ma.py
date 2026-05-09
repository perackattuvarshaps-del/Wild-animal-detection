import streamlit as st
import cv2
from ultralytics import YOLO
import pandas as pd
from datetime import datetime
import winsound 



st.set_page_config(page_title="Wildlife Surveillance", layout="wide")
st.title( "Wildlife Surveillance Camera System")


model = YOLO("C:/Users/Sreeraj/Desktop/machine/best (2).pt")  

TARGET_ANIMALS = ["buffalo", "elephant", "rhino", "zebra"]


# Alerts log

if "alerts" not in st.session_state:
    st.session_state.alerts = pd.DataFrame(columns=["Timestamp", "Animal", "Confidence"])


# Camera 

run = st.sidebar.checkbox("Start Camera")
FRAME_WINDOW = st.image([])

if run:
    video = cv2.VideoCapture(0)

    while run:
        suc, frame = video.read()
        if not suc:
            st.warning("Camera not found")
            break

        # Run YOLO detection
        results = model.predict(frame, stream=True,conf=0.5)
        alert_triggered = False

        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                label = model.names[cls_id]

                if label.lower() in TARGET_ANIMALS :
                    # Draw bounding box
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

                    # Trigger alert
                    alert_triggered = True
                    st.session_state.alerts = pd.concat([
                        st.session_state.alerts,
                        pd.DataFrame([{
                            "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "Animal": label,
                            "Confidence": round(conf, 2)
                        }])
                    ], ignore_index=True)

        # Display frame
        FRAME_WINDOW.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        # Alert with beep
        if alert_triggered:
            st.warning("Animal Detected")
            try:
                 winsound.Beep(1000, 500)
            except:
                pass

    video.release()

#logging
st.subheader("Alerts Log")
st.dataframe(st.session_state.alerts)