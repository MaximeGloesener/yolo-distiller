from ultralytics import YOLO


teacher_model = YOLO("last.pt")

student_model = YOLO("yolo11n.pt")

student_model.train(
    data="data.yaml",
    teacher=teacher_model.model, # None if you don't wanna use knowledge distillation
    distillation_loss="cwd",
    epochs=100,
    batch=16,
    workers=0,
    exist_ok=True,
)