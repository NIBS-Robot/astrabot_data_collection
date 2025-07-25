import pyzed.sl as sl

def main():
    # Attempt to open a camera
    zed = sl.Camera()
    status = zed.open(sl.InitParameters())
    if status != sl.ERROR_CODE.SUCCESS:
        print("Error opening ZED camera:", status)
    else:
        print("Successfully opened ZED camera!")
        zed.close()

if __name__ == "__main__":
    main()
