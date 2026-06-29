import cv2 as cv
import numpy as np
import time 
class ObjectOrientationDetector:
    def __init__(self,source=0):
        self.cap=cv.VideoCapture(source,cv.CAP_DSHOW)
        if not self.cap.isOpened():
            raise ValueError("Error: Cannot access camera or video source")
        self.saliency=cv.saliency.StaticSaliencySpectralResidual_create()
        self.prev_time = time.time()
    def run(self):
        while True:
            ret,frame=self.cap.read()
            if not ret:
                print("Error: Cannot read frame")
                break
            mask = self.segment(frame)
            contours = self.find_contours(mask)
            output=frame.copy()
            curr_time = time.time()
            fps = 1 / (curr_time - self.prev_time)
            self.prev_time = curr_time
            cv.putText(output, f"FPS: {fps:.1f}", (20, 30),
           cv.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

            cv.putText(output, "Object Orientation Detector", (20, 90),
                    cv.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

            cv.putText(output, "Mode: Hybrid CV", (20, 120),
                    cv.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
            if contours:
                contour = max(contours, key=cv.contourArea)

                angle, box, confidence = self.get_orientation(contour)
                cv.drawContours(output, [box], 0, (0,255,0), 2)

                print(f"Angle:{angle:.2f}")
                center = self.get_contour_center(contour)
                if center:
                   
                    cx, cy = center
                    cv.rectangle(output, (cx-50, cy-25), (cx+60, cy+5), (0,0,0), -1)
                    self.draw_axis(output, center, angle)
                    cv.putText(output, f"{angle:.1f}deg",
                   (cx-45, cy),
                    cv.FONT_HERSHEY_SIMPLEX,
                   0.7, (0,255,0), 2)
                    cv.putText(
                        output,
                        f"Conf: {confidence:.1f}%",
                        (20, 60),
                        cv.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 255),
                        2)       
            cv.imshow("Detection",output)
            cv.imshow("Mask",mask)
            cv.imshow("Original",frame)
            if cv.waitKey(1) & 0xFF==ord("q"):
                break
        self.cap.release()
        cv.destroyAllWindows()
    
    def preprocess(self,frame):
        gray=cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
        blurred = cv.GaussianBlur(gray,(5,5),0)
        return blurred
    
    def otsu_mask(self,frame):
        processed=self.preprocess(frame)
        _,mask=cv.threshold(processed,0,255,cv.THRESH_BINARY+cv.THRESH_OTSU)
        return mask
    
    def canny_mask(self,frame):
        processed=self.preprocess(frame)
        edges=cv.Canny(processed,50,150)
        kernel=np.ones((3,3),np.uint8)
        edges=cv.dilate(edges,kernel,iterations=1)
        return edges
    
    def saliency_mask(self,frame):
        
        success,saliency_map= self.saliency.computeSaliency(frame)
        if not success:
            return np.zeros(frame.shape[:2],dtype=np.uint8)
        
        saliency_map=(saliency_map*255).astype("uint8")
        _, mask = cv.threshold(saliency_map, 0, 255,
                       cv.THRESH_BINARY + cv.THRESH_OTSU)
        return mask
    
    def segment(self,frame):
        otsu=self.otsu_mask(frame)
        canny = self.canny_mask(frame)
        saliency=self.saliency_mask(frame)
        votes=(
            (otsu // 255).astype(np.uint8)+
            (canny // 255).astype(np.uint8)+
            (saliency // 255).astype(np.uint8)
        )
        combined = np.where(votes >=2,255,0).astype(np.uint8)
        kernel = np.ones((5,5), np.uint8)
        combined = cv.morphologyEx(combined, cv.MORPH_CLOSE, kernel)
        return combined
    
    def find_contours(self,mask):
        contours,_=cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
        filtered=[]
        for contour in contours:
            area = cv.contourArea(contour)
            x, y, w, h = cv.boundingRect(contour) 
            aspect_ratio = w / (h+1e-5)
            if area > 5000 and 0.2 < aspect_ratio < 5:
                filtered.append(contour)
        return filtered 
    
    def get_orientation_rect(self,contour):
        rect=cv.minAreaRect(contour)
        angle=rect[-1]
        if angle< -45:
            angle+=90
        box=cv.boxPoints(rect)
        box=np.intp(box)
        return angle,box
    
    def get_orientation_pca(self,contour):
        data_pts = contour.reshape(-1, 2).astype(np.float64)
        mean,eigenvectors,eigenvalues=cv.PCACompute2(data_pts,mean=np.empty((0)))
        vx,vy=eigenvectors[0]
        angle=np.arctan2(vy,vx)*180/np.pi
        if angle < -90:
            angle += 180
        elif angle > 90:
            angle -= 180
        return angle
    
    def get_orientation(self,contour):
        rect_angle,box=self.get_orientation_rect(contour)
        pca_angle=self.get_orientation_pca(contour)
        difference=abs(rect_angle-pca_angle)
        difference=min(difference,180-difference)
        if difference<15:
            final_angle=(rect_angle+pca_angle)/2
        else:
            final_angle=pca_angle
        confidence=max(0,100-difference*1.5)
        return final_angle,box,confidence
    
    def get_contour_center(self,contour):
        M=cv.moments(contour)
        if M["m00"]==0:
            return None
        cx=int(M["m10"]/M["m00"])
        cy=int(M["m01"]/M["m00"])
        return (cx,cy)
    
    def draw_axis(self, frame, center, angle, length=100):
        cx, cy = center

        rad = np.deg2rad(angle)

        x2 = int(cx + length * np.cos(rad))
        y2 = int(cy - length * np.sin(rad))

        cv.line(frame, (cx, cy), (x2, y2), (255, 0, 0), 3)
        cv.circle(frame, (cx, cy), 5, (0, 0, 255), -1)

if __name__=="__main__":
    detector=ObjectOrientationDetector()
    detector.run()

