import torch
import cv2
import ssl
import winsound
from threading import Thread
import os

class FireDetection: 
    def __init__(self, model_name):
        self.model = self.load_model(model_name)
        self.classes = self.model.names
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print('Using Device: ', self.device)

    def beep_long(self, frequency=1000, duration=500):
        winsound.Beep(frequency, duration)

    def get_video_capture(self):
        # جرب المسار النسبي والمطلق
        video_paths = [
            'videos/vid3.mov',
            './videos/vid3.mov',
            'c:/Users/1/Desktop/Fire Detection/videos/vid3.mov',
            os.path.join(os.getcwd(), 'videos', 'vid3.mov')
        ]
        
        for path in video_paths:
            if os.path.exists(path):
                print(f"✓ تم العثور على الفيديو: {path}")
                cap = cv2.VideoCapture(path)
                if cap.isOpened():
                    return cap
                
        print("✗ لم يتم العثور على الفيديو في أي من المسارات:")
        for path in video_paths:
            print(f"  - {path}")
        
        # إذا لم تجد الفيديو، استخدم الكاميرا الافتراضية (0)
        print("\nسيتم استخدام الكاميرا الافتراضية بدلاً من ذلك...")
        return cv2.VideoCapture(0)

    def load_model(self, model_name):
        ssl._create_default_https_context = ssl._create_unverified_context
        model = torch.hub.load('ultralytics/yolov5', 'custom', path=model_name, force_reload=True)
        return model
    
    def score_frame(self, frame):
        self.model.to(self.device)
        frame = [frame]
        results = self.model(frame)
        labels, cord = results.xyxyn[0][:, -1], results.xyxyn[0][:, :-1]
        return labels, cord

    def class_to_label(self, x):
        return self.classes[int(x)]

    def plot_boxes(self, results, frame):
        labels, cords = results
        x_shape, y_shape = frame.shape[1], frame.shape[0]
        for i in range(len(labels)):
            row = cords[i]
            if row[4] >= 0.2:
                # تشغيل الصوت في Thread منفصل حتى لا يتوقف الفيديو
                Thread(target=self.beep_long, args=(1000, 500)).start()
                x1, y1, x2, y2 = int(row[0]*x_shape), int(row[1]*y_shape), int(row[2]*x_shape), int(row[3]*y_shape)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, self.class_to_label(labels[i]),
                            (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX,
                            0.9, (255, 0, 0), 2)
        return frame

    def __call__(self):
        cap = self.get_video_capture() 

        if not cap.isOpened():
            print("خطأ: لا يمكن فتح الفيديو!")
            return

        while True:
            ret, frame = cap.read()
            if not ret:
                print("انتهى الفيديو")
                break

            results = self.score_frame(frame) 
            frame2 = self.plot_boxes(results, frame)

            cv2.imshow('FIRE', frame2)
            
            if cv2.waitKey(5) & 0xFF == 27:  # ESC للخروج
                print("تم إيقاف البرنامج")
                break
        
        cap.release()
        cv2.destroyAllWindows()


detector = FireDetection(model_name='best.pt')
detector()