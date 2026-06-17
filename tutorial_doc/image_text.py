import cv2
import os 
import numpy as np
class ImageProcessor:
    def __init__(self):
        self.image=None
    def read_images(self):
        path=input("Enter the path of the image:")
        choice=input("Do you want the image to be read in read in greyscale or color,\n type g for greyscale and c for color: ")
        if choice.lower() == "c":
            self.image = cv2.imread(path)
        else:
            self.image=cv2.imread(path,cv2.IMREAD_GRAYSCALE)
        if self.image is None:
            raise FileNotFoundError("Could not load image.")

        print("Image loaded successfully.")
        print("Shape:", self.image.shape)



    def view_images(self,image,title='IMAGE'):
        print("Press 0 to close the image tab \n")
        if image is None:
            print("Could not load image. Check the path.")
        else:
            cv2.imshow(title,image)
            cv2.waitKey(0)
            cv2.destroyAllWindows()


    def convert_grayscale(self,image=None):
        if image is None:
            image=self.image
        if len(image.shape) == 2:
            return image
        gray_img=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        return gray_img
    
    def resize_fixed(self,image=None,width=640,height=480):
        if image is None:
            image=self.image
        return cv2.resize(image,(width,height))
    
    def resize_scale(self,image=None,scale=0.5):
        if image is None:
            image=self.image
        width=int(image.shape[1]*scale)
        height=int(image.shape[0]*scale)
        return cv2.resize(image,(width,height),interpolation=cv2.INTER_LINEAR)
    
    def resize_aspect(self,image=None,fx=0.5,fy=0.5):
        if image is None:
            image=self.image
        return cv2.resize(image,None,fx=fx,fy=fy,interpolation=cv2.INTER_AREA)
    
    def crop_slice(self,image=None,y1=100,y2=400,x1=200,x2=500):
        if image is None:
            image=self.image
        return image[y1:y2,x1:x2]
    
    def crop_roi(self,image=None,x=100,y=50,w=300,h=200):
        if image is None:
            image=self.image
        return image[y:y+h,x:x+w]
    
    def rotate_90(self,image=None,counterclockwise=False,deg_180=False):
        if image is None:
            image=self.image
        if counterclockwise:
            return cv2.rotate(image,cv2.ROTATE_90_COUNTERCLOCKWISE)
        elif deg_180:
            return cv2.rotate(image, cv2.ROTATE_180)
        else:
            return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)

    def rotate (self,angle,scale,image=None):
        if image is None:
            image=self.image
        height,width=image.shape[:2]
        center=(width//2 , height//2)
        rotation_matrix=cv2.getRotationMatrix2D(center, angle, scale)
        return cv2.warpAffine(image,rotation_matrix,(width,height))
    
    def flip(self,image=None,orientation=1):
        if image is None:
            image=self.image
        return cv2.flip(image,orientation)
    
    def gaussian_blur(self,image=None,value=5):
        if image is None:
            image=self.image
        if (value %2 != 0):
            return cv2.GaussianBlur(image,(value,value),0)
        else:
            print ("Enter an odd value!")
    
    def median_blur(self,image=None,value=5):
        if image is None:
            image=self.image
        if (value %2 != 0):
            return cv2.medianBlur(image,value)
        else:
            print ("Enter an odd value!")

    def bilateral_filter(self,image=None,d=9,sigmaColor=75,sigmaSpace=75):
        if image is None:
            image=self.image
        return cv2.bilateralFilter(image,d=d,sigmaColor=sigmaColor,sigmaSpace=sigmaSpace)

    def save_result(self,image):
        path=input("Enter the path:")
        name=input("Enter the name of the file:")
        save_path=os.path.join(path,name)
        while os.path.exists(save_path):
            print(f"File{name} already exists in {path}.")
            name=input("Enter a new file name")
            save_path=os.path.join(path,name)

        success=cv2.imwrite(save_path,image)
        if success:
            print(f"The File has been successfully saved in {path}")
        else:
            print("Failed to save image")

img=ImageProcessor()
img.read_images()
resized=img.resize_fixed(800,600)
blurred=img.gaussian_blur(resized,value=5)
roi=img.crop_roi(blurred,x=100,y=100,w=300,h=200)
rotated=img.rotate(angle=15,scale=1,image=roi)
img.view_images(rotated,"Final Result")
img.save_result(rotated)
