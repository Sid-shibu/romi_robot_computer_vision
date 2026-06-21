import cv2 as cv
import numpy as np

def frame_reader (source=0):
    cap = cv.VideoCapture(source)
    if not cap.isOpened():
        print("Error: Cannot access camera")
    return cap

def frame_writer(cap):
    width=int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
    height=int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
    fps=cap.get(cv.CAP_PROP_FPS)
    if fps == 0:
        fps=30
    fourcc= cv.VideoWriter_fourcc(*"mp4v")
    return cv.VideoWriter("output.mp4",fourcc,fps,(width,height))

def process_frame(frame):
    angle=None
    hsv=cv.cvtColor(frame,cv.COLOR_BGR2HSV)
    lower=np.array([0,0,0])
    upper=np.array([180,255,80])
    mask=cv.inRange(hsv,lower,upper)
    mask=cv.erode(mask,None,iterations=2)
    mask=cv.dilate(mask,None,iterations=2)
    contours, _=cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
    
    if contours:
        largest=max(contours,key=cv.contourArea)
        if cv.contourArea(largest) >500:
            rect=cv.minAreaRect(largest)
            angle=rect[-1]

            box=np.intp(cv.boxPoints(rect))
            cv.drawContours(frame,[box],0,(0,255,0),2)
            cv.putText(frame,f"Angle:{angle:.1f}",(20,30),cv.FONT_HERSHEY_SIMPLEX,0.7,(0,255,0),2)
     
    return frame,angle 

