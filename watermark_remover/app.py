import base64
import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

def base64_to_image(base64_string):
    """将base64字符串转换为OpenCV图像格式"""
    # 移除 header (e.g., "data:image/png;base64,")
    if ',' in base64_string:
        base64_string = base64_string.split(',')[1]
    
    img_data = base64.b64decode(base64_string)
    nparr = np.frombuffer(img_data, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    return img

def image_to_base64(img):
    """将OpenCV图像转换为base64字符串返回给前端"""
    _, buffer = cv2.imencode('.jpg', img)
    img_str = base64.b64encode(buffer).decode('utf-8')
    return f"data:image/jpeg;base64,{img_str}"

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/process', methods=['POST'])
def process_image():
    try:
        data = request.json
        image_data = data.get('image')  # 原图
        mask_data = data.get('mask')    # 用户涂抹的蒙版

        if not image_data or not mask_data:
            return jsonify({'error': '缺少图片或蒙版数据'}), 400

        # 1. 解析图片
        img = base64_to_image(image_data)
        mask = base64_to_image(mask_data)

        # 2. 处理蒙版
        # OpenCV inpaint 需要单通道的灰度蒙版
        # 将前端传来的蒙版（通常是黑色背景白色笔触）转换为灰度
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
        
        # 确保蒙版中的非零区域（涂抹区域）为完全白色 (255)
        _, mask = cv2.threshold(mask, 10, 255, cv2.THRESH_BINARY)

        # 3. 执行去水印算法 (Inpainting)
        # cv2.INPAINT_TELEA 是基于快速行进方法的修复算法，适合小区域
        # radius=3 是修复半径
        result = cv2.inpaint(img, mask, 3, cv2.INPAINT_TELEA)

        # 4. 返回结果
        result_base64 = image_to_base64(result)
        
        return jsonify({'result': result_base64})

    except Exception as e:
        print(f"Error: {e}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)