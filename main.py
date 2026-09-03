import os
import sys
import subprocess

if __name__ == "__main__":
    # 找到 app.py 的绝对路径，防止路径错误
    current_dir = os.path.dirname(os.path.abspath(__file__))
    app_path = os.path.join(current_dir, "app.py")

    print("🚀 正在为您启动系统，请稍候...")



    subprocess.run([sys.executable, "-m", "streamlit", "run", app_path, "--server.maxUploadSize=500"])