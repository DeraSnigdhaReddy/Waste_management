import streamlit as st 
from tensorflow.keras.models import load_model
import cv2 
import av
import numpy as np 
import tempfile
from collections import Counter 
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase,WebRtcMode

ml=load_model("D:\\Waste Management\\waste_management.h5")

class_name=["Non-Recyclable","Organic","Recyclable"]

st.set_page_config(page_title="Waste management",layout="wide")

st.title("♻ Waste management 🗑🚮")

def draw_predict(frame):
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    blur=cv2.GaussianBlur(gray,(5,5),0)
    _,thresh=cv2.threshold(blur,60,255,cv2.THRESH_BINARY)
    conour,_=cv2.findContours(thresh,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    for c in conour:
        area=cv2.contourArea(c)
        if area>1000:
            x,y,w,h=cv2.boundingRect(c)
            cv2.rectangle(frame,(x,y),(x + w, y + h),(255,0,0),3)
    imgg=cv2.resize(frame,(224,224))
    imgg=imgg/255.0
    exp_dim = np.expand_dims(imgg, axis=0)
    prd=ml.predict(exp_dim)
    response=np.argmax(prd)
    label=class_name[response]
    cv2.putText(frame,f"{label}-{response}",(15,25),cv2.FONT_HERSHEY_SIMPLEX,2,(0,255,0),2)
    return frame,label

tab1, tab2, tab3 = st.tabs(["📂Upload Video","📸Webcam","📺Chatbot"])

with tab1:
    st.header("Upload the Video📽")
    upl=st.file_uploader("Upload the Video",type=["mp4","mkv","avi"])
    prd=[]

    if upl:
        vid_fil=tempfile.NamedTemporaryFile(delete=False)
        vid_fil.write(upl.read()) 

        cap=cv2.VideoCapture(vid_fil.name)
        sf=st.empty()
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame,label=draw_predict(frame)
            prd.append(label)

            frame=cv2.resize(frame,(640,320))
            sf.image(frame,channels="BGR")
        cap.release()
        if prd:
            fn=Counter(prd).most_common(1)[0][0]
            st.success(f"The predicted class is {fn}" )

with tab2:
    st.header("Live Waste Detection from Webcam 🎥")
    if "cam_prd" not in st.session_state:
        st.session_state["cam_prd"] = []

    # live_pred_box = st.empty()

    class simpleprocess(VideoProcessorBase):
        def recv(self, frame):
            img = frame.to_ndarray(format="bgr24")
            img, label = draw_predict(img)
            st.session_state["cam_prd"].append(label)
            print("sdfg",labels)
        
            # st.session_state["cam_pred"] = label
            return av.VideoFrame.from_ndarray(img, format="bgr24")
    webrtc_streamer(
        key="live",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=simpleprocess,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )

    if st.button("📊 Final Output"):
        if st.session_state["cam_prd"]:
            final=Counter(st.session_state["cam_prd"]).most_common(1)[0][0]
            st.success(f"The predicted class {final}")  




# with tab2:
#     st.header("Live video feed Prediction")

#     # Define processor class with label storage
#     class SimpleProcessor(VideoProcessorBase):
#         def _init_(self):
#             self.labels = []

#         def recv(self, frame):
#             img = frame.to_ndarray(format="bgr24")
#             img, label = draw_predict(img)
#             self.labels.append(label)
#             return av.VideoFrame.from_ndarray(img, format="bgr24")

#     # Create video stream
#     ctx = webrtc_streamer(
#         key="live",
#         mode=WebRtcMode.SENDRECV,
#         video_processor_factory=SimpleProcessor,
#         media_stream_constraints={"video": True, "audio": False},
#         async_processing=True,
#     )

#     # Final result on button click
#     if st.button("Final Outcome"):
#         if ctx.video_processor and hasattr(ctx.video_processor, "labels"):
#             if ctx.video_processor.labels:
#                 final = Counter(ctx.video_processor.labels).most_common(1)[0][0]
#                 st.success(f"The predicted class is: {final}")
#             else:
#                 st.warning("No predictions made yet. Please wait a few seconds.")
#         else:
#             st.error("Webcam not initialized or prediction logic failed.")