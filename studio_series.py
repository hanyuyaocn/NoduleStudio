"""Desktop controls for one patient and any number of foreground instances."""
from PySide6.QtCore import Qt,QPointF,QRectF
from PySide6.QtGui import QPixmap,QColor,QImage
from PySide6.QtWidgets import (QDialog,QLabel,QPushButton,QHBoxLayout,QVBoxLayout,QListWidget,
    QListWidgetItem,QComboBox,QMessageBox,QAbstractItemView,QCheckBox,QSlider)
from series_io import COLORS,describe,order_warning
from volume import np


class SeriesDialog(QDialog):
    def __init__(self,parent,paths,cache=None):
        super().__init__(parent)
        self.cache=cache
        self.setObjectName('root')
        self.setWindowTitle('同一患者  /  确认图片顺序')
        self.resize(724,528)
        v=QVBoxLayout(self)
        v.setSpacing(12)
        v.addWidget(QLabel(f'已按文件名中的数字排序，共 {len(paths)} 张。可拖动文件名调整顺序。'))
        row=QHBoxLayout()
        self.files=QListWidget()
        self.files.setDragDropMode(QAbstractItemView.InternalMove)
        self.files.setDefaultDropAction(Qt.MoveAction)
        self.files.setStyleSheet('QListWidget{background:#142537;border:0} QListWidget::item{padding:5px} QListWidget::item:selected{background:#195962}')
        for p in paths:
            item=QListWidgetItem(p.name)
            item.setData(Qt.UserRole,str(p))
            self.files.addItem(item)
        row.addWidget(self.files,1)
        self.preview=QLabel()
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setFixedSize(300,300)
        row.addWidget(self.preview)
        v.addLayout(row)
        rev=QPushButton('反转层序')
        rev.clicked.connect(self.reverse)
        self.hint=QLabel(order_warning(paths))
        self.hint.setStyleSheet('color:#ffce88')
        row=QHBoxLayout()
        row.addWidget(self.hint,1)
        row.addWidget(rev)
        v.addLayout(row)
        self.mode=QComboBox()
        self.mode.addItems(['连续切片  ·  利用相邻层，连接跨层候选','逐张分析  ·  适合零散、缺层图片，不跨层合并'])
        self.mode.setCurrentIndex(0 if len(paths)>=5 and self.hint.text().startswith('文件名编号连续') else 1)
        v.addWidget(self.mode)
        self.same=QCheckBox('已核对为同一患者、相同方向与尺寸，连续模式下层序完整')
        v.addWidget(self.same)
        row=QHBoxLayout()
        back=QPushButton('取消')
        back.clicked.connect(self.reject)
        go=QPushButton('开始本地分析')
        go.setObjectName('action')
        go.setEnabled(False)
        self.same.toggled.connect(go.setEnabled)
        go.clicked.connect(self.accept)
        row.addStretch()
        row.addWidget(back)
        row.addWidget(go)
        v.addLayout(row)
        self.files.currentRowChanged.connect(self.preview_at)
        self.files.model().rowsMoved.connect(self.changed)
        self.mode.currentIndexChanged.connect(lambda _:self.same.setChecked(False))
        self.files.setCurrentRow(len(paths)//2)

    def paths(self):
        from pathlib import Path
        return [Path(self.files.item(i).data(Qt.UserRole)) for i in range(self.files.count())]

    def preview_at(self,i):
        if i>=0:
            from pathlib import Path
            name=self.files.item(i).data(Qt.UserRole)
            pix=QPixmap()
            if self.cache is not None:
                pix.loadFromData(self.cache[Path(name)])
            else:
                pix.load(name)
            if pix.isNull():
                self.preview.setText('预览不可用，请检查原图或先解压。')
            else:
                self.preview.setPixmap(pix.scaled(300,300,Qt.KeepAspectRatio,Qt.SmoothTransformation))

    def changed(self,*args):
        self.hint.setText('已手动调整顺序，请重新核对。')
        self.same.setChecked(False)

    def reverse(self):
        for i in range(self.files.count()-1):
            self.files.insertItem(i,self.files.takeItem(self.files.count()-1))
        self.files.setCurrentRow(0)
        self.changed()


def color(k):
    return QColor(*map(int,COLORS[(k-1)%len(COLORS)]))


class ReferenceViewer(QDialog):
    """Optional comparison, only for pixel-matched public studies after inference."""
    def __init__(self,editor):
        super().__init__(editor)
        from PIL import Image
        from scipy.ndimage import label
        from series_io import overlay
        self.setWindowTitle('多结节样例  /  医生共识对照')
        self.setObjectName('root')
        files=sorted(editor.reference.glob('*.png'))
        ref=np.stack([np.asarray(Image.open(p).convert('L'))>0 for p in files])
        if ref.shape!=editor.data.shape or not ref.any():
            raise ValueError('参考掩膜缺失或尺寸不符。')
        parts,n=label(ref,np.ones((3,3,3),bool))
        objects=describe(parts)
        del parts
        layout=QVBoxLayout(self)
        layout.setSpacing(12)
        def dice(pred):
            return 2*((pred>0)&ref).sum()/(np.count_nonzero(pred)+ref.sum())
        layout.addWidget(QLabel(f'全序列 Dice     模型 {dice(editor.initial):.2%}      当前标注 {dice(editor.mask):.2%}'))
        layout.addWidget(QLabel('参考区域按相邻体素分组。编号与左侧候选不对应，区域数不能直接视为确诊结节数。'))
        choose=QComboBox()
        choose.addItem('跳至参考区域的最大层…')
        for obj in objects:
            choose.addItem(f"参考区域 {obj['id']}   /   层 {obj['first']}–{obj['last']}",obj['z'])
        layout.addWidget(choose)
        row=QHBoxLayout()
        side=min(480,max(230,(self.screen().availableGeometry().width()-120)//2))
        pics=[]
        for text in ('当前标注','医生共识 · 蓝色'):
            box=QVBoxLayout()
            box.addWidget(QLabel(text))
            pic=QLabel()
            pic.setFixedSize(side,side)
            pics.append(pic)
            box.addWidget(pic)
            row.addLayout(box)
        layout.addLayout(row)
        slider=QSlider(Qt.Horizontal)
        slider.setRange(1,len(ref))
        count=QLabel()
        layout.addWidget(slider)
        layout.addWidget(count)
        go=QPushButton('返回工作台并跳至此层')
        layout.addWidget(go)
        def draw(value):
            z=value-1
            rgb=overlay(editor.data[z],editor.mask[z])
            target=np.repeat(editor.data[z,:,:,None],3,axis=2)
            target[ref[z]]=target[ref[z]]*.35+np.array([85,160,255])*.65
            for pic,arr in zip(pics,[rgb,target]):
                h,w=arr.shape[:2]
                q=QImage(arr.data,w,h,3*w,QImage.Format_RGB888)
                pic.setPixmap(QPixmap.fromImage(q).scaled(side,side,Qt.KeepAspectRatio))
            count.setText(f'层 {value} / {len(ref)}     当前标记 {np.count_nonzero(editor.mask[z])} px     共识 {ref[z].sum()} px')
        def jump():
            editor.canvas.reset()
            editor.slice.setValue(slider.value())
            self.accept()
        go.clicked.connect(jump)
        choose.activated.connect(lambda i:slider.setValue(choose.itemData(i)+1) if i else None)
        slider.valueChanged.connect(draw)
        slider.setValue(editor.z+1)
        draw(slider.value())


class InstanceReview:
    def init_review(self,layout):
        self.active_id=1
        self.objects={}
        self.hits=QListWidget()
        self.hits.setStyleSheet('QListWidget {background:#0d1927;border:1px solid #33475a;border-radius:5px} QListWidget::item{padding:5px} QListWidget::item:selected{background:#23495b}')
        self.hits.setFixedHeight(106)
        self.hits.itemClicked.connect(self.jump_item)
        self.hits.itemActivated.connect(self.jump_item)
        self.hits.currentRowChanged.connect(self.choose_row)
        layout.addWidget(self.hits)
        self.current=QLabel()
        self.current.setWordWrap(True)
        layout.addWidget(self.current)
        row=QHBoxLayout()
        add=QPushButton('＋ 新标记')
        add.clicked.connect(self.add_object)
        self.remove=QPushButton('移除选中')
        self.remove.clicked.connect(self.remove_object)
        row.addWidget(add)
        row.addWidget(self.remove)
        layout.addLayout(row)
        self.just_one=QCheckBox('只显示当前编号')
        self.just_one.toggled.connect(lambda _:self.canvas.update())
        layout.addWidget(self.just_one)

    def mask_colors(self,ids):
        colors=COLORS[(ids-1)%len(COLORS)]
        if self.just_one.isChecked():
            sl=self.mask[self.z]
            fg=sl>0
            raw=self.data[self.z][fg]
            grey=raw if self.picture else np.clip((raw.astype(float)-self.level.value())*255/self.width_hu.value()+127.5,0,255).astype('uint8')
            colors[ids!=self.active_id]=grey[ids!=self.active_id,None]
        return colors

    def draw_ids(self,painter,rect):
        sl=self.mask[self.z]
        y,x=np.nonzero(sl)
        ids=sl[y,x]
        for k in np.unique(ids):
            if self.just_one.isChecked() and k!=self.active_id:
                continue
            idx=ids==k
            px=rect.left()+rect.width()*(x[idx].max()+1)/sl.shape[1]
            py=rect.top()+rect.height()*y[idx].min()/sl.shape[0]
            w=68 if k>=1000 else 53
            box=QRectF(max(0,min(px+3,rect.right()-w)),max(rect.top(),py-24),w,22)
            painter.setPen(color(int(k)))
            painter.setBrush(QColor('#09182a'))
            painter.drawRoundedRect(box,4,4)
            painter.drawText(box,Qt.AlignCenter,f'N{int(k):03}')
            painter.setBrush(Qt.NoBrush)

    def update_objects(self):
        self.objects={c['id']:c for c in describe(self.mask)}
        self.hits.blockSignals(True)
        self.hits.clear()
        for k,c in self.objects.items():
            layers=str(c['first']) if c['first']==c['last'] else f"{c['first']}–{c['last']}"
            size=f"{c['size']} px" if self.picture else f"{c['size']*np.prod(self.ct.GetSpacing()):.1f} mm³"
            item=QListWidgetItem(f"N{k:03}   层 {layers}   ·   {size}")
            item.setForeground(color(k))
            item.setData(Qt.UserRole,k)
            item.setToolTip(f"最大层 {c['z']+1}    X {c['x']}    Y {c['y']}")
            self.hits.addItem(item)
            if self.active_id==k:
                self.hits.setCurrentItem(item)
        self.hits.blockSignals(False)
        self.hits.setVisible(bool(self.objects))
        self.hits.setFixedHeight(min(148,12+32*len(self.objects)))
        n=len(self.objects)
        original=len(self.ai_info['candidates'])
        if self.ai_info['input_mode']=='independent':
            self.info.setText(f'逐张模式  ·  自动 {original}，当前 {n} 处\n不同图上的标记不去重。')
        else:
            self.info.setText(f'自动候选 {original}   /   当前标记 {n}\n可能误报或漏检，请逐层复核。')
        self.update_active()

    def update_active(self):
        exists=self.active_id in self.objects
        self.remove.setEnabled(exists)
        text=f'编辑 N{self.active_id:03}' if exists else f'新增 N{self.active_id:03} · 画笔勾画'
        self.current.setText(text)
        self.current.setStyleSheet('color:'+color(self.active_id).name())
        self.canvas.update()

    def choose_row(self,i):
        if i>=0:
            self.cancel()
            self.active_id=self.hits.item(i).data(Qt.UserRole)
            self.update_active()

    def select_pixel(self,x,y):
        ident=int(self.mask[self.z,y,x])
        if ident in self.objects:
            self.hits.setCurrentRow(list(self.objects).index(ident))
            self.choose_row(self.hits.currentRow())

    def jump_item(self,item):
        k=item.data(Qt.UserRole)
        self.hits.setCurrentItem(item)
        self.choose_row(self.hits.row(item))
        obj=self.objects[k]
        self.canvas.reset()
        self.slice.setValue(obj['z']+1)
        self.canvas.zoom=2
        rect=self.canvas.rect_ct()
        x=(obj['x']+.5)/self.data.shape[2]
        y=(obj['y']+.5)/self.data.shape[1]
        self.canvas.pan=QPointF((.5-x)*rect.width(),(.5-y)*rect.height())
        self.refresh()

    def add_object(self):
        if self.next_id>65535:
            QMessageBox.warning(self,'标记','编号已用完。')
            return
        self.cancel()
        self.active_id=self.next_id
        self.next_id+=1
        self.hits.setCurrentRow(-1)
        self.mode.setCurrentIndex(0)
        self.show_mask.setChecked(True)
        self.update_active()

    def remove_object(self):
        if self.active_id not in self.objects:
            return
        self.cancel()
        idx=np.array(self.objects[self.active_id]['layers'])-1
        self.snapshot(idx)
        for z in idx:
            self.mask[z][self.mask[z]==self.active_id]=0
        self.update_objects()
        self.refresh()

    def snapshot(self,indices=None):
        if indices is None:
            indices=[self.z]
        if self.ai_info['input_mode']=='independent' and self.active_id in self.objects and self.z+1 not in self.objects[self.active_id]['layers'] and self.mode.currentIndex()!=1 and list(indices)==[self.z]:
            self.active_id=self.next_id
            self.next_id+=1
        self.history.append((self.z,indices,self.mask[indices],self.active_id))
        self.history=self.history[-30:]
        while len(self.history)>1 and sum(entry[2].nbytes for entry in self.history)>128*1024**2:
            self.history.pop(0)
        self.dirty=True

    def undo(self):
        self.cancel()
        if self.history:
            z,idx,mask,self.active_id=self.history.pop()
            self.mask[idx]=mask
            self.dirty=True
            self.slice.setValue(z+1)
            self.update_objects()
            self.refresh()

