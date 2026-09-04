from ultralytics import YOLO
import cv2

# 加载模型
model = YOLO('models/best.pt')

# 读取图片（把路径改成你的图片）
img = cv2.imread(r"C:\Users\jia\Desktop\1686.rf.809fb1b51c607e5cf787e44ef4ddd7b8.jpg")

# 推理
results = model(img, conf=0.1)

# 在图片上绘制检测结果
annotated = results[0].plot()

# 显示结果
cv2.imshow("检测结果", annotated)
cv2.waitKey(0)  # 按任意键关闭窗口
cv2.destroyAllWindows()

# 打印检测信息
print('检测到目标数:', len(results[0].boxes))
for box in results[0].boxes:
    print('类别ID:', int(box.cls), '置信度:', float(box.conf)), float(box.conf)