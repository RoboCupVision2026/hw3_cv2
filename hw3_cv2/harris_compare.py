from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont

SOURCE=Path("/home/tianyi/下载/lena.jpg")
OUTPUT=Path(__file__).resolve().with_name("harris_compare.png")
SIZES=(3,7,13)
REFERENCE=SIZES[1]
BORDER=2+1+max(SIZES)//2

def harris_response(ix,iy,size):
    window=(size,size)
    xx=ix**2
    yy=iy**2
    xy=ix*iy
    a=cv2.GaussianBlur(xx,window,3.0)
    b=cv2.GaussianBlur(xy,window,3.0)
    c=cv2.GaussianBlur(yy,window,3.0)
    determinant=a*c-b**2
    trace=a+c
    return determinant-0.04*trace**2

def select_corners(response,threshold):
    candidates=response>threshold
    candidates[:BORDER,:]=False
    candidates[-BORDER:,:]=False
    candidates[:,:BORDER]=False
    candidates[:,-BORDER:]=False
    neighborhood=np.ones((7,7),dtype=np.uint8)
    peaks=cv2.dilate(response,neighborhood)
    corners=candidates&(response==peaks)
    return candidates,corners

def compare_points(first,second):
    left,right=np.argwhere(first),np.argwhere(second)
    delta=left[:,None,:]-right[None,:,:]
    distances=np.sum(delta**2,axis=2)
    pairs=np.argwhere(distances<=2**2)
    used_left,used_right=set(),set()
    for i,j in sorted(pairs,key=lambda pair:distances[tuple(pair)]):
        if i not in used_left and j not in used_right:
            used_left.add(i)
            used_right.add(j)
    matched=np.zeros_like(first)
    other=second.copy()
    for i in used_left:
        matched[tuple(left[i])]=True
    for j in used_right:
        other[tuple(right[j])]=False
    return matched,first&~matched,other

def response_image(response):
    ratio=np.maximum(response,0)/max(float(response.max()),1e-12)
    return (255*np.sqrt(ratio)).astype(np.uint8)

def panel(canvas,index,pixels,layers=()):
    row,col=divmod(index,3)
    x0=LEFT+col*STEP
    y0=TOP+row*STEP+(HEADER if row else 0)
    draw=ImageDraw.Draw(canvas)
    tile=Image.fromarray(pixels).resize((SIDE,SIDE),Image.Resampling.BILINEAR)
    canvas.paste(tile,(x0,y0))
    for mask,color in layers:
        for y,x in np.argwhere(mask):
            cx=x0+(x+0.5)*tile.width/mask.shape[1]
            cy=y0+(y+0.5)*tile.height/mask.shape[0]
            draw.ellipse((cx-5,cy-5,cx+5,cy+5),fill=color,outline="white")

SIDE,STEP=440,456
LEFT,TOP,HEADER=114,68,58
FONT=ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",26,index=2)
COLORS=("#00865f","#d92548","#1264dc")

def main():
    bgr=cv2.imread(str(SOURCE))
    if bgr is None:
        raise OSError(f"无法读取图片 {SOURCE}")
    rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
    gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY).astype(np.float32)
    smooth=cv2.GaussianBlur(gray,(5,5),0.9)
    iy,ix=np.gradient(smooth)
    manual={n:harris_response(ix,iy,n) for n in SIZES}
    library={n:cv2.cornerHarris(smooth,blockSize=n,ksize=3,k=0.04) for n in SIZES}
    t1=max(0.02*float(manual[REFERENCE].max()),1e-12)
    t2=max(0.02*float(library[REFERENCE].max()),1e-12)
    canvas=Image.new("RGB",(LEFT+3*STEP+12,TOP+4*STEP+HEADER+12),"white")
    draw=ImageDraw.Draw(canvas)
    titles=("原图",f"手写响应  {REFERENCE}×{REFERENCE}",f"OpenCV 响应  {REFERENCE}×{REFERENCE}")
    for col,title in enumerate(titles):
        center=LEFT+col*STEP+SIDE//2
        draw.text((center,TOP//2),title,font=FONT,fill="#28323b",anchor="mm")
        label,color=(("手写",COLORS[1]),("OpenCV",COLORS[2]),("匹配",COLORS[0]))[col]
        y=TOP+SIDE+(STEP-SIDE+HEADER)//2
        x=center-draw.textlength(label,font=FONT)/2-14
        draw.ellipse((x,y-8,x+16,y+8),fill=color)
        draw.text((x+28,y),label,font=FONT,fill="#28323b",anchor="lm")
    panel(canvas,0,rgb)
    panel(canvas,1,response_image(manual[REFERENCE]))
    panel(canvas,2,response_image(library[REFERENCE]))
    for row,n in enumerate(SIZES,start=1):
        a=select_corners(manual[n],t1)[1]
        b=select_corners(library[n],t2)[1]
        groups=compare_points(a,b)
        both,only_a,only_b=(int(mask.sum()) for mask in groups)
        middle=TOP+row*STEP+HEADER+SIDE//2
        draw.text((LEFT//2,middle),f"{n}×{n}",font=FONT,fill="#28323b",anchor="mm")
        panel(canvas,3*row,rgb,[(a,COLORS[1])])
        panel(canvas,3*row+1,rgb,[(b,COLORS[2])])
        panel(canvas,3*row+2,gray.astype(np.uint8),zip(groups,COLORS))
        label=f"匹配 {both}    仅手写 {only_a}    仅 OpenCV {only_b}"
        print(f"{n}×{n}    手写 {a.sum()}    OpenCV {b.sum()}    {label}")
    canvas.save(OUTPUT)
    print(f"已生成 {OUTPUT}")

if __name__=="__main__":
    main()
