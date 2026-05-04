import face_recognition
import cv2
import numpy as np
import os
from datetime import datetime
from flask import Flask, render_template, Response, jsonify
import csv

app = Flask(__name__)

faces_folder = "faces"
known_encodings = []
known_names = []

for filename in os.listdir(faces_folder):
    if filename.endswith((".jpg", ".png", ".jpeg")):
        img = face_recognition.load_image_file(f"{faces_folder}/{filename}")
        encoding = face_recognition.face_encodings(img)
        if encoding:
            known_encodings.append(encoding[0])
            known_names.append(os.path.splitext(filename)[0].upper())
            print(f"Loaded: {os.path.splitext(filename)[0].upper()}")


def get_csv_filename():
    today = datetime.now().strftime("%Y-%m-%d")
    filename = f"Attendance_{today}.csv"
    if not os.path.exists(filename):
        with open(filename, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Name", "Time", "Date"])
        print(f"📄 Created new attendance file: {filename}")
    return filename


def mark_attendance(name):
    filename = get_csv_filename()
    with open(filename, "r") as f:
        lines = f.readlines()
        names_logged = [line.split(",")[0] for line in lines[1:]]  
    if name not in names_logged:
        with open(filename, "a", newline="") as f:
            writer = csv.writer(f)
            now = datetime.now()
            writer.writerow([name, now.strftime("%H:%M:%S"), now.strftime("%Y-%m-%d")])
        print(f" Marked: {name}")


camera = cv2.VideoCapture(0)

def generate_frames():
    while True:
        success, frame = camera.read()
        if not success:
            break

        small = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

        face_locations = face_recognition.face_locations(rgb)
        face_encodings = face_recognition.face_encodings(rgb, face_locations)

        for enc, loc in zip(face_encodings, face_locations):
            matches = face_recognition.compare_faces(known_encodings, enc)
            name = "UNKNOWN"
            distances = face_recognition.face_distance(known_encodings, enc)
            if len(distances) > 0:
                best = np.argmin(distances)
                if matches[best]:
                    name = known_names[best]
                    mark_attendance(name)

            top, right, bottom, left = [v * 4 for v in loc]
            color = (0, 255, 0) if name != "UNKNOWN" else (0, 0, 255)
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            cv2.rectangle(frame, (left, bottom - 35), (right, bottom), color, cv2.FILLED)
            cv2.putText(frame, name, (left + 6, bottom - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        _, buffer = cv2.imencode(".jpg", frame)
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")


@app.route("/")
def index():
    return render_template("index.html")

@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/attendance_data")
def attendance_data():
    filename = get_csv_filename()
    records = []
    with open(filename, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            records.append(row)
    return jsonify(records)


@app.route("/all_dates")
def all_dates():
    files = [f for f in os.listdir(".") if f.startswith("Attendance_") and f.endswith(".csv")]
    dates = sorted([f.replace("Attendance_", "").replace(".csv", "") for f in files], reverse=True)
    return jsonify(dates)


@app.route("/attendance_data/<date>")
def attendance_by_date(date):
    filename = f"Attendance_{date}.csv"
    if not os.path.exists(filename):
        return jsonify([])
    records = []
    with open(filename, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            records.append(row)
    return jsonify(records)

if __name__ == "__main__":
    print("Open http://localhost:5000 in your browser")
    app.run(debug=False)