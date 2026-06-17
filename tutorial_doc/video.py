import cv2 as cv
cap=cv.VideoCapture(0)

width=int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
height=int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
fps=60.0

fourcc=cv.VideoWriter_fourcc(*"mp4v")
out=cv.VideoWriter("output.mp4",fourcc,fps,(width,height))

if not out.isOpened():
    print("Error:Cannot open video writer")
    exit()
while True:
    ret,frame=cap.read()
    if not ret:
        break
    out.write(frame)
    cv.imshow("Recording",frame)
    if cv.waitKey(1)& 0xFF==ord("q"):
        break
cap.release()
out.release()
cv.destroyAllWindows()