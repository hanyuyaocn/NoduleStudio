"""Offline binary CT annotation workstation."""
from pathlib import Path
from volume import read_ct, binary, save_case, demo, grow, sitk, np, scores
from PySide6.QtCore import Qt, QPointF, QRectF, QThread, Signal
from PySide6.QtGui import QPainter, QImage, QColor, QShortcut, QPen
from PySide6.QtWidgets import (QApplication, QWidget, QLabel, QPushButton, QVBoxLayout,
    QHBoxLayout, QFormLayout, QSlider, QSpinBox, QLineEdit, QFileDialog, QMessageBox,
    QCheckBox, QComboBox, QFrame, QScrollArea)
from PIL import Image, ImageDraw


class Scanner(QThread):
    done = Signal(object,object)
    failed = Signal(str)

    def __init__(self, parent):
        super().__init__(parent)
        self.ct=parent.ct
        self.picture=parent.picture

    def run(self):
        try:
            from automatic_scan import scan
            self.done.emit(*scan(self.ct,self.picture))
        except Exception as exc:
            self.failed.emit(str(exc))


class Canvas(QWidget):
    def __init__(self, app):
        super().__init__()
        self.app = app
        self.setMouseTracking(True)
        self.setCursor(Qt.CrossCursor)
        self.setMinimumSize(340,340)
        self.reset()

    def reset(self):
        self.zoom = 1
        self.pan = QPointF()
        self.last = self.drag = self.cursor_at = None
        self.poly = []
        self.update()

    def rect_ct(self):
        sx,sy,_ = self.app.ct.GetSpacing()
        w,h,_ = self.app.ct.GetSize()
        scale = min(self.width()/(w*sx),self.height()/(h*sy))*self.zoom
        width, height = w*sx*scale,h*sy*scale
        return QRectF((self.width()-width)/2,(self.height()-height)/2,width,height).translated(self.pan)

    def coords(self, pos):
        r = self.rect_ct()
        if not r.contains(pos):
            return None
        w,h,_ = self.app.ct.GetSize()
        return min(w-1,int((pos.x()-r.x())*w/r.width())),min(h-1,int((pos.y()-r.y())*h/r.height()))

    def paintEvent(self, event):
        a = self.app
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#070d15"))
        grey = a.data[a.z] if a.picture else np.clip((a.data[a.z].astype(float)-a.level.value())*255/a.width_hu.value()+127.5,0,255).astype("uint8")
        rgb = np.repeat(grey[:,:,None],3,axis=2)
        if a.show_mask.isChecked():
            m = a.mask[a.z]>0
            alpha = a.alpha.value()/100
            colors = a.mask_colors(a.mask[a.z][m]) if hasattr(a,'mask_colors') else np.array([20,238,185])
            rgb[m] = rgb[m]*(1-alpha)+colors*alpha
        h,w = grey.shape
        r = self.rect_ct()
        p.drawImage(r,QImage(rgb.data,w,h,w*3,QImage.Format_RGB888))
        if a.show_mask.isChecked() and hasattr(a,'draw_ids'):
            a.draw_ids(p,r)
        p.setPen(QPen(QColor("#ffcc72"),2))
        points = [r.topLeft()+QPointF((x+.5)*r.width()/w,(y+.5)*r.height()/h) for x,y in self.poly]
        for i,point in enumerate(points):
            if i:
                p.drawLine(points[i-1],point)
            p.drawEllipse(point,2,2)
        if self.cursor_at and a.mode.currentIndex()<2:
            p.setPen(QColor("#ffffff"))
            d = a.radius.value()+.5
            p.drawEllipse(self.cursor_at,d*r.width()/w,d*r.height()/h)
        p.end()

    def wheelEvent(self, e):
        delta = 1 if e.angleDelta().y>0 else -1
        if e.modifiers() & Qt.ControlModifier:
            zoom = np.clip(self.zoom*1.25**delta,1,16)
            pos = e.position()-QPointF(self.width()/2,self.height()/2)
            self.pan = pos-(pos-self.pan)*(zoom/self.zoom)
            self.zoom = zoom
            self.update()
        elif self.last is None:
            self.app.slice.setValue(self.app.z+1+delta)

    def mousePressEvent(self,e):
        a = self.app
        if e.button() == Qt.MiddleButton:
            self.drag = e.position()
            return
        if self.poly and e.button() == Qt.RightButton:
            if len(self.poly)>=3:
                a.snapshot()
                im = Image.new("L",(a.mask.shape[2],a.mask.shape[1]))
                ImageDraw.Draw(im).polygon(self.poly,fill=1)
                target=a.mask[a.z]
                target[(np.asarray(im)>0)&(target==0)] = getattr(a,'active_id',1)
                a.refresh()
                if hasattr(a,'update_objects'):
                    a.update_objects()
            self.poly.clear()
            self.update()
            return
        xy = self.coords(e.position())
        if xy is None or e.button()!=Qt.LeftButton:
            return
        if hasattr(a,'select_pixel') and e.modifiers() & Qt.ControlModifier:
            a.select_pixel(*xy)
            return
        a.show_mask.setChecked(True)
        mode = a.mode.currentIndex()
        if mode==2:
            self.poly.append(xy)
            self.update()
        elif mode==4:
            a.ai(*xy)
        elif mode==3:
            a.seed(*xy)
        else:
            a.snapshot()
            self.last = xy
            self.stroke(xy)

    def stroke(self,xy):
        a = self.app
        r = a.radius.value()
        mask = a.mask[a.z]
        n = max(abs(i-j) for i,j in zip(xy,self.last))+1
        for x,y in np.linspace(self.last,xy,n).round().astype(int):
            x0,y0 = max(0,x-r),max(0,y-r)
            sub = mask[y0:y+r+1,x0:x+r+1]
            yy,xx = np.ogrid[:sub.shape[0],:sub.shape[1]]
            area=(xx+x0-x)**2+(yy+y0-y)**2<=r*r
            ident=getattr(a,'active_id',1)
            if a.mode.currentIndex()==0:
                sub[area&(sub==0)]=ident
            else:
                sub[area&(sub==ident)]=0
        self.last = xy
        a.refresh()

    def mouseMoveEvent(self,e):
        self.cursor_at = e.position()
        if self.drag is not None:
            self.pan += e.position()-self.drag
            self.drag = e.position()
        xy = self.coords(e.position())
        if xy:
            x,y = xy
            a = self.app
            a.hover.setText(f"X {x}   Y {y}   Z {a.z}     {a.data[a.z,y,x]:.1f} "+("灰度" if a.picture else "HU"))
            if self.last is not None:
                self.stroke(xy)
        self.update()

    def mouseReleaseEvent(self,e):
        if self.last is not None and hasattr(self.app,'update_objects'):
            self.app.update_objects()
        self.last = self.drag = None


class Marker(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Nodule  /  肺结节标注工作台    ·    Research only")
        self.resize(1150,790)
        self.dirty = False
        self.history = []
        self.busy = False
        self.canvas = Canvas(self)
        layout = QHBoxLayout(self)
        main = QVBoxLayout()
        layout.addLayout(main,1)
        self.title,self.stats,self.hover = QLabel(),QLabel(),QLabel("鼠标移至图像查看 CT 值")
        self.title.setStyleSheet("font-size:18px; font-weight:bold; color:#70ead4")
        main.addWidget(self.title)
        main.addWidget(self.canvas,1)
        self.slice = QSlider(Qt.Horizontal)
        self.slice.valueChanged.connect(self.navigate)
        main.addWidget(self.slice)
        main.addWidget(self.stats)
        main.addWidget(self.hover)
        main.addWidget(QLabel("滚轮翻层    ·    Ctrl + 滚轮缩放    ·    中键平移    ·    Esc 取消轮廓"))
        panel = QFrame()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(324)
        scroll.setWidget(panel)
        layout.addWidget(scroll)
        side = QVBoxLayout(panel)

        def heading(s):
            label = QLabel(s)
            label.setStyleSheet("color:#64ddcc; font-weight:600; padding:5px 0")
            side.addWidget(label)

        def button(name,fn):
            b = QPushButton(name)
            b.clicked.connect(fn)
            side.addWidget(b)
            return b

        def number(form,name,low,high,value):
            box = QSpinBox()
            box.setRange(low,high)
            box.setValue(value)
            box.valueChanged.connect(lambda _: self.canvas.update())
            form.addRow(name,box)
            return box

        heading("01    影像   /   INPUT")
        button("打开单张胸部 CT  ·  PNG / JPG",lambda: self.load("picture"))
        button("自动寻找并标记候选  ·  无需点选",self.detect).setStyleSheet("background:#0d736c;font-weight:bold")
        self.hits=QComboBox()
        self.hits.activated.connect(self.jump)
        side.addWidget(self.hits)
        self.notice=QLabel()
        self.notice.setWordWrap(True)
        self.notice.setStyleSheet("color:#ffcc72")
        side.addWidget(self.notice)
        button("病例集与模型报告",self.report)
        button("练习病例  ·  LIDC-IDRI-0001",self.practice)
        button("打开 CT  ·  NIfTI",lambda: self.load("ct"))
        button("打开 DICOM 序列文件夹",lambda: self.load("dicom"))
        self.volume_buttons=[button("载入已有标注",lambda: self.load("mask")),
            button("载入外部预测并编辑",lambda: self.load("prediction")),
            button("与参考掩膜比较",self.compare)]
        heading("02    标注   /   EDIT")
        self.mode = QComboBox()
        self.mode.addItems(["画笔    B","橡皮擦    E","多边形    P","三维区域生长    G","AI 分割  ·  点击结节中心    A"])
        self.mode.currentIndexChanged.connect(self.cancel)
        side.addWidget(self.mode)
        side.addWidget(QLabel("多边形右键闭合，生长工具单击种子"))
        form = QFormLayout()
        side.addLayout(form)
        self.radius = number(form,"笔刷半径 px",0,50,3)
        self.threshold = number(form,"生长下限 HU",-1024,1500,-320)
        self.limit = number(form,"生长半径 mm",1,50,15)
        button("撤销    Ctrl + Z",self.undo)
        heading("03    显示   /   VIEW")
        self.show_mask = QCheckBox("显示掩膜    M")
        self.show_mask.setChecked(True)
        self.show_mask.toggled.connect(lambda _: self.canvas.update())
        side.addWidget(self.show_mask)
        form = QFormLayout()
        side.addLayout(form)
        self.alpha = number(form,"不透明度 %",0,100,55)
        self.width_hu = number(form,"窗宽",1,6000,1500)
        self.level = number(form,"窗位",-2000,3000,-400)
        button("还原视图",self.canvas.reset)
        heading("04    导出   /   EXPORT")
        form = QFormLayout()
        side.addLayout(form)
        self.author,self.lesion = QLineEdit(),QLineEdit("N01")
        form.addRow("标注人代号",self.author)
        form.addRow("结节编号",self.lesion)
        for field in (self.author,self.lesion):
            field.textEdited.connect(self.modified)
        save_button = QPushButton("保存新版本    Ctrl + S")
        save_button.clicked.connect(self.save)
        save_button.setStyleSheet("background:#55dbc5;color:#0b1b28;font-weight:bold")
        controls = QVBoxLayout()
        layout.removeWidget(scroll)
        layout.addLayout(controls)
        controls.addWidget(scroll)
        controls.addWidget(save_button)
        side.addStretch()
        for key,fn in (("Ctrl+Z",self.undo),("Ctrl+S",self.save),("Esc",self.cancel)):
            QShortcut(key,self,activated=fn)
        self.setStyleSheet("""
        QWidget {background:#101a29;color:#e2eaf5;font:14px 'Microsoft YaHei UI'}
        QScrollArea {border:0}
        QPushButton,QComboBox,QLineEdit,QSpinBox {background:#203147;border:1px solid #344961;border-radius:5px;padding:5px}
        QPushButton:hover {background:#33506c}
        QSlider::groove:horizontal {height:6px;background:#2b4258}
        QSlider::handle:horizontal {background:#64ddcc;width:15px;margin:-5px 0;border-radius:6px}
        """)
        self.practice()

    def practice(self):
        if not self.discard():
            return
        path = Path(__file__).resolve().parent / "example" / "image.nii.gz"
        if path.exists():
            self.install(read_ct(path),"LIDC-IDRI-0001   /   64³ ROI   ·   练习病例","LIDC-IDRI-0001_9720603192_ROI")
        else:
            self.install(demo()[0],"合成练习  ·  右侧亮圆点","synthetic")

    def compare(self):
        path = QFileDialog.getOpenFileName(self,"选择参考掩膜",str(Path(__file__).resolve().parent / "example"),"NIfTI (*.nii.gz *.nii)")[0]
        if path:
            try:
                values = scores(self.mask,binary(path,self.ct),self.ct.GetSpacing())
                message = "\n".join(f"{k}    {v:.4f}" if v is not None else k+"    —" for k,v in values.items())
                QMessageBox.information(self,"全体积比较",message)
            except Exception as exc:
                QMessageBox.warning(self,"无法评分",str(exc))

    def keyPressEvent(self,e):
        key = e.text().lower()
        if key and key in ("bep" if self.picture else "bepga"):
            self.mode.setCurrentIndex("bepga".index(key))
        elif key=="m":
            self.show_mask.toggle()
        else:
            super().keyPressEvent(e)

    def modified(self):
        self.dirty = True
        self.refresh()

    def install(self,ct,name,source):
        self.ct = ct
        self.picture = source=="picture"
        self.clear_hits()
        for item in self.volume_buttons+[self.threshold,self.limit,self.level,self.width_hu]:
            item.setEnabled(not self.picture)
        self.mode.setCurrentIndex(0)
        for i in (3,4):
            self.mode.model().item(i).setEnabled(not self.picture)
        self.data = sitk.GetArrayViewFromImage(ct)
        self.source = source
        self.title.setText(name[:52])
        self.mask = np.zeros(self.data.shape,np.uint8)
        self.initial = None
        self.ai_info = None
        self.history.clear()
        self.dirty = False
        self.lesion.setText("N01")
        self.canvas.reset()
        self.hover.setText("鼠标移至图像查看灰度" if self.picture else "鼠标移至图像查看 CT 值")
        self.show_mask.setChecked(True)
        self.slice.setRange(1,len(self.data))
        self.slice.setValue(len(self.data)//2+1)
        self.navigate(self.slice.value())

    def navigate(self,value):
        self.z = value-1
        self.cancel()
        self.refresh()

    def cancel(self,*args):
        self.canvas.poly.clear()
        self.canvas.last = None
        self.canvas.update()

    def refresh(self):
        count = np.count_nonzero(self.mask[self.z])
        detail="单图 · 无物理间距" if self.picture else "间距 "+" × ".join(f"{v:.3g}" for v in self.ct.GetSpacing())+" mm"
        self.stats.setText(f"切片  {self.z+1} / {len(self.data)}     |     本层 {count} px     |     "+detail+("     • 未保存" if self.dirty else ""))
        self.canvas.update()

    def snapshot(self,indices=None):
        if indices is None:
            indices = [self.z]
        self.history.append((self.z,indices,self.mask[indices]))
        self.history = self.history[-30:]
        while len(self.history)>1 and sum(row[2].nbytes for row in self.history)>128*1024**2:
            self.history.pop(0)
        self.dirty = True

    def undo(self):
        self.cancel()
        if self.history:
            z,indices,data = self.history.pop()
            self.mask[indices] = data
            self.dirty = True
            self.slice.setValue(z+1)
            self.refresh()

    def seed(self,x,y):
        try:
            draft = grow(self.data,(self.z,y,x),self.ct.GetSpacing(),self.threshold.value(),self.limit.value())
            self.snapshot(np.flatnonzero(draft.any(axis=(1,2))))
            self.mask |= draft
            self.refresh()
        except ValueError as exc:
            QMessageBox.warning(self,"生长",str(exc))

    def report(self):
        from PySide6.QtGui import QDesktopServices
        from PySide6.QtCore import QUrl
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(__file__).resolve().parent/"report.html")))

    def clear_hits(self):
        self.hits.clear()
        self.hits.hide()
        self.notice.setText("仅研究用 · 候选需复核。请用完整横断面，单图推荐 512×512 肺窗。")

    def detect(self):
        if self.busy:
            return
        if min(self.data.shape[1:])<256:
            QMessageBox.information(self,"需要完整横断面","请打开完整胸部 CT 或 Full_CT 文件夹中的单张图片。当前图像过小。")
            return
        if (self.mask.any() or self.canvas.poly) and QMessageBox.question(self,"替换草稿","如发现候选，将替换当前标注并清空撤销历史。继续？",QMessageBox.Yes|QMessageBox.No,QMessageBox.No)!=QMessageBox.Yes:
            return
        self.busy=True
        self.notice.setText("正在本机搜索候选，请稍候…")
        self.setEnabled(False)
        self.worker=Scanner(self)
        self.worker.done.connect(self.accept_scan)
        self.worker.failed.connect(self.scan_error)
        self.worker.finished.connect(self.finish_scan)
        self.worker.start()

    def finish_scan(self):
        self.busy=False
        self.setEnabled(True)
        self.worker.deleteLater()

    def scan_error(self,message):
        self.notice.setText("自动搜索失败，已保留原有标注。")
        QMessageBox.warning(self,"搜索失败",message)

    def accept_scan(self,mask,info):
        hits=info["candidates"]
        if not hits:
            self.notice.setText("本次未找到达到阈值的候选。不能排除结节，原有标注已保留。")
            return
        self.cancel()
        self.clear_hits()
        self.mask=mask
        self.initial=mask.copy()
        self.ai_info=info
        self.history.clear()
        self.dirty=True
        self.show_mask.setChecked(True)
        self.mode.setCurrentIndex(0)
        self.notice.setText(f"自动初稿共 {len(hits)} 个候选，可能误报或漏检。请逐个复核后保存。")
        self.lesion.setText("candidate-set")
        for i,c in enumerate(hits,1):
            self.hits.addItem(f"候选 {i}   层 {c['z']+1}    X {c['x']}    Y {c['y']}",c)
        self.hits.show()
        self.jump(0)

    def jump(self,i):
        c=self.hits.itemData(i)
        if not c:
            return
        self.canvas.reset()
        self.slice.setValue(c['z']+1)
        self.canvas.zoom=2
        bounds=self.canvas.rect_ct()
        x=(c['x']+.5)/self.data.shape[2]
        y=(c['y']+.5)/self.data.shape[1]
        self.canvas.pan=QPointF((.5-x)*bounds.width(),(.5-y)*bounds.height())
        self.refresh()

    def ai(self,x,y):
        if self.mask.any() and QMessageBox.question(self,"AI 初稿","用 AI 结果替换当前掩膜并重置撤销记录？",QMessageBox.Yes|QMessageBox.No,QMessageBox.No)!=QMessageBox.Yes:
            return
        self.hover.setText("ClickUNet 正在本机推理，请稍候…")
        self.hover.repaint()
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            from infer import infer
            draft,info=infer(self.ct,(x,y,self.z))
        except Exception as exc:
            QMessageBox.warning(self,"AI 推理失败",str(exc))
            return
        finally:
            QApplication.restoreOverrideCursor()
            self.hover.setText("鼠标移至图像查看 CT 值")
        if not draft.any():
            QMessageBox.information(self,"AI 分割","未产生前景，原标注已保留。")
            return
        self.history.clear()
        self.mask=draft
        self.initial=draft.copy()
        self.clear_hits()
        self.ai_info=info
        self.dirty=True
        self.mode.setCurrentIndex(0)
        self.refresh()

    def discard(self):
        return not (self.dirty or self.canvas.poly) or QMessageBox.question(
            self,"未保存","放弃未保存的修改？", QMessageBox.Yes | QMessageBox.No,QMessageBox.No)==QMessageBox.Yes

    def load(self,kind):
        filt="CT slice (*.png *.jpg *.jpeg)" if kind=="picture" else "NIfTI (*.nii.gz *.nii)"
        path = QFileDialog.getExistingDirectory(self,"单个 CT 序列") if kind=="dicom" else QFileDialog.getOpenFileName(self,"打开 "+kind,"",filt)[0]
        if not path or not self.discard():
            return
        try:
            if kind in ("mask","prediction"):
                data = binary(path,self.ct)
                self.clear_hits()
                self.mask = data
                self.initial = data.copy() if kind=="prediction" else None
                self.ai_info = None
                self.history.clear()
                self.cancel()
                self.dirty = kind=="prediction"
                self.show_mask.setChecked(True)
                self.slice.setValue(int(data.sum(axis=(1,2)).argmax())+1)
                self.refresh()
            elif kind=="picture":
                from automatic_scan import read_picture
                self.install(read_picture(path),Path(path).name,kind)
            else:
                self.install(read_ct(path),Path(path).name,kind)
        except Exception as exc:
            QMessageBox.warning(self,"载入失败",str(exc))

    def save(self):
        if self.canvas.poly:
            QMessageBox.warning(self,"轮廓未闭合","请先右键闭合或按 Esc 取消。")
            return
        folder = QFileDialog.getExistingDirectory(self,"选择保存位置，将新建版本文件夹")
        if folder:
            try:
                if self.picture:
                    from automatic_scan import save_picture
                    dest=save_picture(folder,self.ct,self.mask,self.author.text(),self.lesion.text(),self.initial,self.ai_info)
                else:
                    dest = save_case(folder,self.ct,self.mask,self.author.text(),self.lesion.text(),self.source,self.initial,self.ai_info)
                self.dirty = False
                self.refresh()
                QMessageBox.information(self,"已保存",str(dest))
            except Exception as exc:
                QMessageBox.warning(self,"保存失败",str(exc))

    def closeEvent(self,e):
        if self.busy or not self.discard():
            e.ignore()


if __name__=="__main__":
    app = QApplication([])
    from PySide6.QtGui import QFontDatabase
    if Path("C:/Windows/Fonts/msyh.ttc").exists():
        QFontDatabase.addApplicationFont("C:/Windows/Fonts/msyh.ttc")
    window = Marker()
    window.show()
    app.exec()

