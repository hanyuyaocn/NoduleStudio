"""Nodule Studio • portable offline CT research viewer."""
import sys,os,json,hashlib,traceback,subprocess
from version import VERSION
from pathlib import Path
if __name__=='__main__':
    def deny_network(event,args):
        if event in ('socket.connect','socket.getaddrinfo','socket.sendto','socket.sendmsg','urllib.Request'):
            raise PermissionError('Nodule Studio only processes local files.')
    sys.addaudithook(deny_network)
from PySide6.QtWidgets import (QApplication,QWidget,QFrame,QLabel,QHBoxLayout,QVBoxLayout,
    QPushButton,QComboBox,QSlider,QSpinBox,QCheckBox,QStackedWidget,QMessageBox,QFileDialog,
    QProgressBar,QSizePolicy,QScrollArea,QButtonGroup)
from PySide6.QtCore import Qt,QThread,Signal,QTimer,QPointF,QEventLoop
from PySide6.QtGui import QIcon,QPainter,QShortcut,QFontDatabase,QColor,QPen,QPolygonF
from studio_engine import HOME,DATA,open_input,run
from volume import sitk,np,read_ct
from marker import Canvas,Marker
from series_io import prepare_paths,read_stack,export_review,local_path,snapshot_drop,DROP_HINT
from studio_series import SeriesDialog,InstanceReview
from studio_metrics import evaluate,summary,details,write_metrics

INPUT_DIR=HOME.parent if getattr(sys,"frozen",False) else Path.cwd()
checking=False

STYLE="""
QWidget {font:14px "Microsoft YaHei UI"; color:#e2eaf2}
QWidget#root {background:#0b1320}
QMessageBox {background:#101f30}
QMessageBox QLabel {background:#101f30;color:#f4f8fe}
QMessageBox QPushButton {min-width:66px}
QFrame#panel {background:#121f30;border:1px solid #26374a;border-radius:12px}
QFrame#drop {background:#101f30;border:1px dashed #46607a;border-radius:16px}
QLabel#brand {font: bold 22px "Segoe UI";color:white}
QLabel#h {font:bold 18px "Microsoft YaHei UI";color:#f4f8fe}
QLabel#quiet {color:#a8bbcf;font-size:13px}
QLabel#mint {color:#60e5cf;font-weight:bold}
QLabel#amber {color:#ffca81;font-size:13px}
QPushButton,QComboBox,QSpinBox {background:#203248;border:1px solid #32475e;border-radius:7px;padding:7px 12px}
QPushButton:hover,QComboBox:hover {border-color:#5adcc7;background:#233e52}
QPushButton:checked,QPushButton#action {background:#53dfc7;border-color:#53dfc7;color:#072322;font-weight:bold}
QPushButton#action:hover {background:#83f2dc}
QPushButton:disabled,QComboBox:disabled {color:#75889d;background:#243144;border-color:#26384b}
QComboBox QAbstractItemView {background:#192a3e;color:white;selection-background-color:#216761}
QSlider::groove:horizontal {background:#334a62;height:5px;border-radius:2px}
QSlider::sub-page:horizontal {background:#43bcae}
QSlider::handle:horizontal {background:#71edce;width:15px;margin:-5px 0;border-radius:7px}
QProgressBar {border:none;background:#172c3e;max-height:5px}
QProgressBar::chunk {background:#4edac6}
QScrollArea,QScrollArea>QWidget>QWidget {background:transparent;border:none}
QToolTip {background:#142538;color:white}
"""


def label(text,style=''):
    w=QLabel(text)
    w.setObjectName(style)
    w.setTextFormat(Qt.PlainText)
    return w


def button(text,fn,primary=False):
    b=QPushButton(text)
    if primary:
        b.setObjectName('action')
    b.setCursor(Qt.PointingHandCursor)
    b.clicked.connect(fn)
    return b


def panel(kind='panel'):
    w=QFrame()
    w.setObjectName(kind)
    v=QVBoxLayout(w)
    v.setContentsMargins(16,14,16,14)
    v.setSpacing(10)
    return w,v


def line(*items):
    row=QHBoxLayout()
    row.setSpacing(10)
    for item in items:
        if isinstance(item,int):
            row.addStretch(item)
        else:
            row.addWidget(item)
    return row


def slider():
    w=QSlider(Qt.Horizontal)
    w.setMinimum(1)
    return w


def failure(stage,exc):
    if isinstance(exc,MemoryError):
        reason='可用内存不足。请关闭其他占用内存的程序，再导入同一组切片。'
    elif isinstance(exc,FileNotFoundError) and stage!='模型推理':
        reason=DROP_HINT
    elif isinstance(exc,PermissionError):
        reason='无法访问文件。请确认所在目录可读，并使用本机已解压的文件。'
    else:
        reason=str(exc).strip() or '程序未返回详细信息。请从本机已解压的文件夹重新导入。'
    return f'{stage}失败（{type(exc).__name__}）\n{reason}'


class Layers(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedSize(96,92)

    def paintEvent(self,event):
        p=QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        for y,stroke,fill in [(62,'#377c83','#173943'),(48,'#46acac','#18454f'),(34,'#62ead5','#1c555b')]:
            p.setPen(QPen(QColor(stroke),2))
            p.setBrush(QColor(fill))
            p.drawPolygon(QPolygonF([QPointF(48,y-19),QPointF(87,y),QPointF(48,y+19),QPointF(9,y)]))
        p.setPen(QPen(QColor('#95ffeb'),3))
        p.drawLine(39,34,57,34)
        p.drawLine(48,27,48,41)
        p.end()


class Job(QThread):
    result=Signal(object,object,object,bool)
    failed=Signal(str)
    progress=Signal(int)

    def __init__(self,paths,individual=False,review=False,phase4=False,cache=None):
        super().__init__()
        self.path=paths[0]
        self.paths=paths
        self.individual=individual
        self.review=review
        self.phase4=phase4
        self.cache=cache

    def run(self):
        stage='读取影像'
        try:
            if len(self.paths)>1 or self.cache is not None:
                ct,picture=read_stack(self.paths,self.cache),True
            else:
                ct,picture=open_input(self.path)
            self.cache=None
            stage='模型推理'
            mask,info=run(ct,picture,self.progress.emit,individual=self.individual,instances=True,study=True,review=self.review,phase4=self.phase4)
            self.result.emit(ct,mask,info,picture)
        except Exception as exc:
            self.failed.emit(failure(stage,exc))
        finally:
            self.cache=None


class Assessment(QThread):
    result=Signal(object)
    failed=Signal(str)
    def __init__(self,t,path):
        super().__init__(t)
        self.args=(t.ct,t.paths,t.picture,t.initial,t.ai_info['input_mode'],path)
    def run(self):
        try:self.result.emit(evaluate(*self.args))
        except Exception as ex:self.failed.emit(failure('评估',ex))


class Tester(QWidget,InstanceReview):
    __test__=False
    cancel=Marker.cancel
    navigate=Marker.navigate

    def __init__(self):
        super().__init__()
        self.busy=self.dirty=False
        self.history=[]
        self.picture=False
        self.ct=None
        self.initial=None
        self.source_path=None
        v=QVBoxLayout(self)
        v.setContentsMargins(0,4,0,0)
        self.title=label('Nodule Studio','brand')
        self.title.setMinimumWidth(150)
        self.progress=QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.hide()
        self.browse=button('选择文件',self.pick,True)
        self.folder=button('打开文件夹',self.pick_folder)
        self.study_mode=QComboBox()
        self.study_mode.addItems([
            '扩展复核  ·  保留更多候选（0.975）  |  PNG / JPG / NIfTI / DICOM',
            '严格筛选  ·  仅留高分候选（0.999）  |  PNG / JPG / NIfTI / DICOM',
            'Phase 4  ·  3D 复核（完整 CT）  |  NIfTI / DICOM 序列文件夹'])
        self.study_mode.setMinimumWidth(475)
        self.study_mode.setToolTip('选择模式后导入影像。更改模式后请重新导入。')
        self.mode_label=label('分析模式','quiet')
        self.updates=button('检查更新',self.update_settings)
        self.updates.setContextMenuPolicy(Qt.CustomContextMenu)
        self.updates.customContextMenuRequested.connect(self.update_menu)
        self.updates.setToolTip('默认每 12 小时最多查询一次 GitHub 版本。右键可关闭自动检查，影像只在本机处理。')
        self.updates.setVisible(getattr(sys,'frozen',False))
        v.addLayout(line(self.title,1,self.updates,self.folder,self.browse))
        self.update_timer=QTimer(self)
        self.update_timer.timeout.connect(lambda:self.update_settings(auto=True))
        if getattr(sys,'frozen',False) and not checking:
            self.update_timer.start(3600*1000)
            QTimer.singleShot(8000,lambda:self.update_settings(auto=True))
        v.addLayout(line(self.mode_label,self.study_mode,1))
        v.addWidget(self.progress)
        self.message=label('','quiet')
        self.message.hide()
        v.addWidget(self.message)
        self.stack=QStackedWidget()
        v.addWidget(self.stack,1)
        drop,d=panel('drop')
        d.addStretch()
        d.addWidget(Layers(),0,Qt.AlignHCenter)
        self.drop_title=label('拖入胸部 CT 或切片图片','h')
        self.drop_title.setStyleSheet("font: bold 23px 'Microsoft YaHei UI';")
        self.drop_types=label('PNG   /   JPG   /   NIfTI   /   DICOM 序列文件夹','mint')
        self.hint=label('','quiet')
        self.hint.setWordWrap(True)
        self.hint.setMinimumHeight(44)
        for field in [self.drop_title,self.drop_types,self.hint]:
            field.setAlignment(Qt.AlignCenter)
            d.addWidget(field)
        d.addSpacing(6)
        self.open_files=button('选择影像',self.pick,True)
        self.open_dir=button('打开文件夹',self.pick_folder)
        for b in (self.open_files,self.open_dir):b.setMinimumSize(140,42)
        d.addLayout(line(1,self.open_files,self.open_dir,1))
        d.addSpacing(20)
        private=label('本机离线处理   ·   请使用去标识化影像   ·   研究结果需人工复核','quiet')
        private.setAlignment(Qt.AlignCenter)
        d.addWidget(private)
        d.addStretch()
        self.stack.addWidget(drop)
        self.folder.hide()
        self.browse.hide()
        self.study_mode.currentIndexChanged.connect(self.explain)
        self.explain()
        workspace=QWidget()
        self.stack.addWidget(workspace)
        body=QHBoxLayout(workspace)
        body.setContentsMargins(0,0,0,0)
        left,l=panel()
        body.addWidget(left,1)
        self.canvas=Canvas(self)
        self.canvas.setMinimumSize(260,260)
        l.addWidget(self.canvas,1)
        self.slice=slider()
        self.slice.valueChanged.connect(self.navigate)
        self.status=label('','mint')
        l.addLayout(line(self.slice,self.status))
        self.hover=label('','quiet')
        l.addWidget(self.hover)
        right,r=panel()
        right.setFixedWidth(302)
        body.addWidget(right)
        controls=QWidget()
        scroll=QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(controls)
        r.addWidget(scroll,1)
        col=QVBoxLayout(controls)
        col.setContentsMargins(0,0,5,3)
        col.setSpacing(11)
        self.info=label('','amber')
        self.info.setWordWrap(True)
        col.addWidget(self.info)
        self.ggn_button=button('磨玻璃 · 点选勾画',self.enable_ggn)
        self.ggn_button.setToolTip('点击可疑区域中心。CT 使用三维模型，图片使用当前层的局部对比度。Ctrl+Z 撤销。')
        col.addWidget(self.ggn_button)
        self.init_review(col)
        self.show_mask=QCheckBox('显示分割掩膜   M')
        self.show_mask.setChecked(True)
        self.show_mask.toggled.connect(lambda _:self.canvas.update())
        col.addWidget(self.show_mask)
        self.alpha=slider()
        self.alpha.setRange(0,100)
        self.alpha.setValue(62)
        self.alpha.valueChanged.connect(lambda _: self.canvas.update())
        col.addLayout(line(label('不透明度'),self.alpha))
        self.mode=QComboBox()
        self.mode.addItems(['画笔','橡皮擦','多边形 · 右键闭合','磨玻璃 · 点选'])
        self.mode.currentIndexChanged.connect(self.cancel)
        col.addLayout(line(label('修订'),self.mode))
        self.radius=QSpinBox()
        self.radius.setRange(0,50)
        self.radius.setValue(3)
        col.addLayout(line(label('半径 px'),self.radius,button('撤销',self.undo)))
        self.width_hu=QSpinBox()
        self.level=QSpinBox()
        for widget,low,high,default in [(self.width_hu,1,6000,1500),(self.level,-2000,3000,-400)]:
            widget.setRange(low,high)
            widget.setValue(default)
            widget.valueChanged.connect(lambda _:self.canvas.update())
        self.windowing=QWidget()
        wl=line(label('窗宽'),self.width_hu,label('窗位'),self.level)
        wl.setContentsMargins(0,0,0,0)
        self.windowing.setLayout(wl)
        col.addWidget(self.windowing)
        col.addWidget(button('还原视图',self.canvas.reset))
        tip=label('单击列表跳转，Ctrl + 单击选标记\n画笔和橡皮仅修改选中编号\n滚轮翻层  ·  Ctrl + 滚轮缩放\n中键平移  ·  Esc 取消多边形','quiet')
        tip.setWordWrap(True)
        col.addWidget(tip)
        col.addStretch()
        self.metrics=label('','quiet')
        self.metrics.setWordWrap(True)
        r.addWidget(self.metrics)
        self.assess_button=button('选择参考掩膜并评估',self.pick_reference)
        r.addWidget(self.assess_button)
        self.include_images=QCheckBox('附带原图导出（默认关闭）')
        self.include_images.setToolTip('默认仅导出掩膜和统计。勾选后，PNG/JPG 同时附带原图与叠加图，CT 附带影像副本。')
        r.addWidget(self.include_images)
        r.addWidget(button('导出结果   Ctrl + S',self.save,True))
        for key,fn in [('Ctrl+Z',self.undo),('Ctrl+S',self.save),('M',self.show_mask.toggle),('Esc',self.cancel)]:
            s=QShortcut(key,self,activated=lambda f=fn:self.ct is not None and not self.busy and f())
            s.setContext(Qt.WidgetWithChildrenShortcut)

    def enable_ggn(self):
        self.mode.setCurrentIndex(3)
        self.message.setText('点击疑似磨玻璃区域中心生成新标记   ·   '+('图片仅勾画当前层' if self.picture else '完整 CT 跨层勾画')+'   ·   Ctrl+Z 撤销')

    def seed(self,x,y):
        from ggn import propose
        if self.busy or self.next_id>65535:return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            points=propose(self.data,(self.z,y,x),None if self.picture else self.ct.GetSpacing(),DATA/'Phase4')
        except Exception as exc:
            self.message.setText(failure('辅助勾画',exc))
            return
        finally:
            QApplication.restoreOverrideCursor()
        occupied=self.mask[points]>0
        if occupied.any():
            self.message.setText('轮廓与已有标记重叠，未修改。请直接修订已有标记。')
            return
        layers=np.unique(points[0])
        self.active_id=self.next_id
        self.next_id+=1
        self.snapshot(layers)
        self.mask[points]=self.active_id
        self.show_mask.setChecked(True)
        self.mode.setCurrentIndex(0)
        self.update_objects()
        self.refresh()
        self.message.setText(f'辅助勾画 N{self.active_id:03}  ·  第 {layers.min()+1}–{layers.max()+1} 层  ·  请逐层核对，Ctrl+Z 可撤销。此轮廓不代表确诊。')

    def update_menu(self,point):
        from PySide6.QtWidgets import QMenu
        flag=HOME.parent/'.NoduleStudio-offline'
        menu=QMenu(self)
        menu.setStyleSheet('QMenu {background:#15263b; color:white;} QMenu::item {padding:8px;} QMenu::item:selected {background:#276262;}')
        toggle=menu.addAction('开启自动检查' if flag.exists() else '关闭自动检查')
        if menu.exec(self.updates.mapToGlobal(point))==toggle:
            try:
                if flag.exists(): flag.unlink()
                else: flag.touch()
            except OSError: QMessageBox.warning(self,'更新','请检查程序目录的写入权限。')
        menu.deleteLater()

    def update_settings(self,checked=False,*,auto=False):
        if auto and (self.busy or (HOME.parent/'.NoduleStudio-offline').exists()):
            return
        helper=HOME/'UpdateCheck.exe'
        try:
            subprocess.Popen([str(helper)]+(['--auto'] if auto else []),cwd=HOME,close_fds=True)
        except OSError:
            if not auto: QMessageBox.warning(self,'更新不可用','请用完整的便携版 EXE 重新解包。')

    def explain(self):
        i=self.study_mode.currentIndex()
        self.drop_title.setText('拖入完整胸部 CT' if i==2 else '拖入胸部 CT 或切片图片')
        self.drop_types.setText('NIfTI   /   单个 DICOM 序列文件夹' if i==2 else 'PNG   /   JPG   /   NIfTI   /   DICOM 序列文件夹')
        self.hint.setText(['连续图片可整文件夹拖入，压缩包请先解压。可能出现更多误报。单张或逐张模式使用基础模型，不应用序列阈值。',
                           '减少低分候选，可能增加漏检。单张或逐张模式使用基础模型，不应用序列阈值。',
                           '使用三维信息补充和筛选候选，需要原始 HU 值与层间距。普通图片请切换到扩展复核。'][i])

    def pick(self):
        pattern='CT (*.nii *.nii.gz *.dcm)' if self.study_mode.currentIndex()==2 else '影像 (*.png *.jpg *.jpeg *.nii *.nii.gz *.dcm)'
        names=QFileDialog.getOpenFileNames(self,'选择同一患者的影像',str(INPUT_DIR),pattern)[0]
        if names:
            self.start(names)

    def pick_folder(self):
        name=QFileDialog.getExistingDirectory(self,'选择同一患者的图片或单个 DICOM 序列文件夹',str(INPUT_DIR))
        if name:
            self.start(Path(name))

    def discard(self):
        return not (self.dirty or self.canvas.poly) or QMessageBox.question(self,'未保存','放弃手工修改？',QMessageBox.Yes|QMessageBox.No,QMessageBox.No)==QMessageBox.Yes

    def start(self,path,*,dropped=False):
        if self.busy or not self.discard():
            return
        try:
            paths=prepare_paths(path if isinstance(path,(list,tuple)) else [path])
        except Exception as exc:
            self.error(failure('检查输入',exc))
            return
        if self.study_mode.currentIndex()==2 and paths[0].suffix.lower() in ('.jpg','.jpeg','.png'):
            self.error('Phase 4 仅适用于有 HU 值的完整 CT。请切换到扩展复核或严格筛选后导入图片。')
            return
        cache=None
        if dropped:
            try:
                cache=snapshot_drop(paths)
            except Exception as exc:
                self.error(failure('接收拖放文件',exc))
                return
            # Return control to Explorer or the archive manager before opening a
            # modal dialog. References to its temporary filenames may then expire.
            self.busy=True
            self.study_mode.setEnabled(False)
            def resume():
                self.busy=False
                self.study_mode.setEnabled(True)
                self.begin(paths,cache)
            QTimer.singleShot(0,resume)
            return
        self.begin(paths)

    def begin(self,paths,cache=None):
        individual=False
        if len(paths)>1:
            dialog=SeriesDialog(self,paths,cache)
            accepted=dialog.exec()
            dialog.cache=None
            dialog.deleteLater()
            if not accepted:
                return
            paths=dialog.paths()
            individual=dialog.mode.currentIndex()==1
        self.busy=True
        self.message.show()
        self.study_mode.setEnabled(False)
        self.progress.setTextVisible(True)
        self.progress.setStyleSheet("QProgressBar{min-height:19px;max-height:19px;text-align:center;background:#203248;border-radius:4px;color:white} QProgressBar::chunk{background:#08736d;border-radius:4px}")
        self.message.setText('正在本机读取并分割，请稍候…')
        self.progress.setValue(0)
        self.progress.show()
        self.stack.setEnabled(False)
        self.folder.setEnabled(False)
        self.browse.setEnabled(False)
        self.job=Job(paths,individual,self.study_mode.currentIndex()==0,self.study_mode.currentIndex()==2,cache)
        self.job.progress.connect(self.progress.setValue)
        self.job.result.connect(self.accept)
        self.job.failed.connect(self.error)
        self.job.finished.connect(self.finish)
        self.job.start()

    def error(self,text):
        text=text.strip() or '读取未完成。请检查文件并重试。'
        self.message.setWordWrap(True)
        self.message.setText(text.replace('\n','  ')[:160])
        self.message.show()
        box=QMessageBox(QMessageBox.Warning,'无法处理',text[:650],QMessageBox.Ok,self)
        box.setTextFormat(Qt.PlainText)
        box.exec()

    def finish(self):
        self.busy=False
        self.study_mode.setEnabled(True)
        self.stack.setEnabled(True)
        self.folder.setEnabled(True)
        self.browse.setEnabled(True)
        self.progress.hide()
        self.job.deleteLater()

    def accept(self,ct,mask,info,picture):
        self.source_path=self.job.path
        self.paths=self.job.paths
        self.ct=ct
        self.picture=picture
        self.data=sitk.GetArrayViewFromImage(ct)
        self.mask=mask
        self.initial=mask.copy()
        self.ai_info=info
        self.dirty=False
        self.history.clear()
        self.title.setText(f'图片组  ·  {len(self.paths)} 张' if len(self.paths)>1 else ('单张图片' if picture else 'CT 序列'))
        name=info['model']
        if name=='SliceNet-60':
            name+=' · 严格' if info['cutoff']>.99 else ' · 扩展'
        self.title.setText(name)
        self.title.setObjectName('h')
        self.title.setStyleSheet("font: bold 16px 'Microsoft YaHei UI';")
        self.mode_label.setText('下次导入')
        self.browse.show()
        self.folder.show()
        self.canvas.reset()
        self.show_mask.setChecked(True)
        self.mode.setCurrentIndex(0)
        self.windowing.setVisible(not picture)
        self.width_hu.setValue(1500)
        self.level.setValue(-400)
        hits=info['candidates']
        self.active_id=1
        self.next_id=max(2,len(hits)+1)
        self.just_one.setChecked(False)
        self.include_images.setChecked(False)
        self.update_objects()
        self.metrics.setText('缺少参考标注，无法计算准确率。')
        self.metrics.setToolTip('评估原始模型预测；手动修改不参与计算。')
        self.assess_button.setText('选择参考掩膜文件夹并评估' if picture and len(self.paths)>1 else '选择参考掩膜并评估')
        self.hover.setText('原图像素坐标从 0 开始')
        self.message.setText('单图模式   /   灰度值，无物理间距' if picture else '完整 CT 模式   /   层间距 %.2f mm'%ct.GetSpacing()[2])
        self.stack.setCurrentIndex(1)
        self.slice.setRange(1,len(self.data))
        self.slice.setValue(hits[0]['z']+1 if hits else len(self.data)//2+1)
        self.navigate(self.slice.value())
        if hits:
            self.jump_item(self.hits.item(0))

    def refresh(self):
        if self.picture:
            mode={'picture':'单张','ordered':'连续切片','independent':'逐张分析'}[self.ai_info['input_mode']]
            self.message.setText(f'{mode}   /   无物理间距   /   '+self.paths[self.z].name[:50])
        self.status.setText(f'{self.z+1} / {len(self.data)}    ·    {np.count_nonzero(self.mask[self.z])} px'+('   已修改' if self.dirty else ''))
        self.canvas.update()

    def pick_reference(self):
        if self.busy or self.ct is None:return
        if self.picture and len(self.paths)>1:
            path=QFileDialog.getExistingDirectory(self,'选择独立参考目录，每一层均需同名黑白 PNG',str(INPUT_DIR))
        else:
            path=QFileDialog.getOpenFileName(self,'选择同一病例已对齐的独立二值参考掩膜',str(INPUT_DIR),'黑白掩膜 (*.png)' if self.picture else 'NIfTI 掩膜 (*.nii *.nii.gz)')[0]
        if path:self.start_assess(Path(path))

    def start_assess(self,path):
        self.busy=True
        for widget in (self.stack,self.study_mode,self.browse,self.folder):widget.setEnabled(False)
        self.ai_info.pop('evaluation',None)
        self.metrics.setText('正在评估原始预测…')
        self.job=Assessment(self,path)
        self.job.result.connect(self.scored)
        self.job.failed.connect(self.score_error)
        self.job.finished.connect(self.finish)
        self.job.start()

    def score_error(self,msg):
        self.metrics.setText('参考标注不可用，未计算准确率。')
        self.metrics.setToolTip('')
        if not checking:QMessageBox.warning(self,'无法评估',msg[:420])

    def scored(self,result):
        self.ai_info['evaluation']=result
        self.metrics.setText(summary(result))
        self.metrics.setToolTip(details(result))
        if not checking:QMessageBox.information(self,'评估原始预测 · 导出时附带 metrics.csv',details(result))

    def save(self):
        if self.canvas.poly:
            QMessageBox.warning(self,'未闭合','请右键完成多边形或按 Esc 取消。')
            return
        dest=QFileDialog.getExistingDirectory(self,'选择结果文件夹',str(INPUT_DIR))
        if not dest:
            return
        try:
            out=export_review(dest,self.ct,self.mask,self.initial,self.ai_info,self.picture,self.include_images.isChecked())
            write_metrics(out,self.ai_info)
            self.dirty=False
            self.refresh()
            QMessageBox.information(self,'保存成功',str(out))
        except Exception as exc:
            QMessageBox.warning(self,'导出失败',str(exc))


class Studio(QWidget):
    def __init__(self):
        super().__init__()
        self.setObjectName('root')
        self.setWindowTitle(f'Nodule Studio Lite {VERSION}   /   肺结节标注')
        self.setWindowIcon(QIcon(str(DATA/'studio.ico')))
        self.setStyleSheet(STYLE)
        self.resize(1090,760)
        self.setAcceptDrops(True)
        layout=QVBoxLayout(self)
        layout.setContentsMargins(22,16,22,12)
        layout.setSpacing(12)
        self.test=Tester()
        layout.addWidget(self.test)
        geo=QApplication.primaryScreen().availableGeometry()
        self.resize(min(self.width(),geo.width()-32),min(self.height(),geo.height()-60))

    def dragEnterEvent(self,e):
        if not self.test.busy and e.mimeData().hasUrls() and all(u.isLocalFile() for u in e.mimeData().urls()):
            e.acceptProposedAction()

    def dropEvent(self,e):
        if self.test.busy:
            return
        paths=[Path(u.toLocalFile()) for u in e.mimeData().urls() if u.isLocalFile()]
        if not paths:
            return
        if e.possibleActions() & Qt.CopyAction:
            e.setDropAction(Qt.CopyAction)
            e.accept()
        else:
            e.ignore()
            return
        self.test.start(paths,dropped=True)

    def closeEvent(self,e):
        if self.test.busy:
            QMessageBox.information(self,'处理中','请等待本次推理完成再关闭。')
            e.ignore()
        elif not self.test.discard():
            e.ignore()


def verify(ui):
    # The verification harness accepts only local inputs, with no bundled cases.
    out=local_path(os.environ['STUDIO_CHECK_DIR'])
    if out.drive.upper()!='D:':raise ValueError('Use D drive for local verification')
    t=ui.test
    QApplication.processEvents()
    ui.grab().save(str(out/'start.png'))
    path=Path(sys.argv[sys.argv.index('--verify')+1])
    t.study_mode.setCurrentIndex(int(sys.argv[sys.argv.index('--mode')+1]))
    errors=[]
    t.error=errors.append
    if '--series' in sys.argv:
        def confirm():
            dlg=QApplication.activeModalWidget()
            if isinstance(dlg,SeriesDialog):
                dlg.mode.setCurrentIndex(0)
                dlg.same.setChecked(True)
                dlg.accept()
        if '--drop' not in sys.argv:QTimer.singleShot(120,confirm)
    if '--drop' in sys.argv:
        from PySide6.QtCore import QMimeData,QUrl,QPoint
        from PySide6.QtGui import QDropEvent,QDragEnterEvent
        mime=QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(path))])
        enter=QDragEnterEvent(QPoint(100,180),Qt.CopyAction,mime,Qt.LeftButton,Qt.NoModifier)
        drop=QDropEvent(QPointF(100,180),Qt.CopyAction,mime,Qt.LeftButton,Qt.NoModifier)
        QApplication.sendEvent(ui,enter)
        QApplication.sendEvent(ui,drop)
        assert enter.isAccepted() and drop.isAccepted()
        if '--series' in sys.argv:QTimer.singleShot(120,confirm)
        QApplication.processEvents()
    else:
        t.start(path)
    assert t.busy and not errors,errors
    loop=QEventLoop()
    t.job.finished.connect(loop.quit)
    QTimer.singleShot(600000,loop.quit)
    loop.exec()
    assert not errors and not t.busy,errors
    t.snapshot()
    # A brush edit and its undo snapshot are both limited to the current plane.
    t.mask[t.z,0,0]=1-int(bool(t.mask[t.z,0,0]))
    t.undo()
    assert np.array_equal(t.mask,t.initial)
    if '--ref' in sys.argv:
        t.start_assess(Path(sys.argv[sys.argv.index('--ref')+1]))
        assess_loop=QEventLoop()
        t.job.finished.connect(assess_loop.quit)
        QTimer.singleShot(120000,assess_loop.quit)
        assess_loop.exec()
        assert not t.busy and 'evaluation' in t.ai_info
    else:assert 'evaluation' not in t.ai_info
    QApplication.processEvents()
    ui.grab().save(str(out/'review.png'))
    if '--export' in sys.argv:
        dest=export_review(out,t.ct,t.mask,t.initial,t.ai_info,t.picture,False)
        write_metrics(dest,t.ai_info)
        assert (dest/'metrics.csv').exists()==('--ref' in sys.argv)
        if not t.picture:
            f=read_ct(dest/'prediction.nii.gz')
            assert f.IsSameImageGeometryAs(t.ct)
            assert np.array_equal(sitk.GetArrayViewFromImage(f),t.mask>0)
    record=dict(model=t.ai_info['model'],threshold=t.ai_info['cutoff'],slices=len(t.data),count=len(t.ai_info['candidates']),binary=hashlib.sha256((t.mask>0).tobytes()).hexdigest())
    record['evaluation']=t.ai_info.get('evaluation')
    (out/'check.json').write_text(json.dumps(record))


if __name__=='__main__':
    if getattr(sys,'frozen',False):
        os.chdir(HOME)
    checking='--verify' in sys.argv
    if checking:os.environ['QT_QPA_PLATFORM']='offscreen'
    app=QApplication([])
    app.setStyle('Fusion')
    if checking:
        for face in ('msyh.ttc','msyhbd.ttc','segoeui.ttf','segoeuib.ttf'):
            QFontDatabase.addApplicationFont(str(Path(os.environ['WINDIR'])/'Fonts'/face))
    try:
        ui=Studio()
        ui.show()
        if checking:verify(ui)
        else:sys.exit(app.exec())
    except Exception:
        if checking:
            (local_path(os.environ['STUDIO_CHECK_DIR'])/'error.txt').write_text(traceback.format_exc(),encoding='utf8')
            sys.exit(1)
        QMessageBox.critical(None,'Nodule Studio Lite','启动失败，请检查程序与模型文件。\n'+traceback.format_exc()[-500:])
        sys.exit(1)
