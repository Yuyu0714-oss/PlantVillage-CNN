import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image

# 網頁設定
st.set_page_config(
    page_title="AI 植物病害辨識系統",
    page_icon="🌱"
)

# 讀取類別名稱
split = torch.load("app_classes.pth")
classes = split["classes"]

# 建立與訓練時相同的 CNN 架構
class BasicCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 128),
            nn.ReLU(),
            nn.Linear(128, len(classes))
        )

    def forward(self, x):
        return self.network(x)

# 載入訓練完成的模型
@st.cache_resource
def load_model():
    model = BasicCNN()
    model.load_state_dict(
        torch.load("cnn_model.pth", map_location="cpu")
    )
    model.eval()
    return model

model = load_model()

# 影像前處理
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# 網頁介面
st.title("🌱 AI 植物病害辨識系統")
st.caption("Plant Disease Detection System")

st.sidebar.header("模型資訊")
st.sidebar.write("辨識模型：CNN")
st.sidebar.write("分類數量：38")
st.sidebar.write("測試準確率：92.31%")

# 使用者上傳圖片
uploaded_file = st.file_uploader(
    "請上傳植物葉片圖片",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="上傳的植物圖片", width=350)

    if st.button("開始辨識"):

        input_tensor = transform(image).unsqueeze(0)

        with torch.no_grad():
            output = model(input_tensor)
            probabilities = torch.softmax(output, dim=1)

        scores, indices = torch.topk(probabilities, 3)

        prediction = classes[indices[0][0].item()]
        confidence = scores[0][0].item()

        st.subheader("辨識結果")
        st.success(prediction)

        st.metric(
            "辨識信心分數",
            f"{confidence * 100:.2f}%"
        )

        st.progress(confidence)

        st.subheader("前三名預測結果")

        for score, index in zip(scores[0], indices[0]):
            st.write(
                f"{classes[index.item()]}："
                f"{score.item() * 100:.2f}%"
            )
            st.progress(score.item())

        st.caption("信心分數不代表病害嚴重程度。")