"""Prepare full, uncropped axial inputs. Training and inference use the same lung window."""
from volume import np, sitk, read_ct, Path
import csv


def window(a):
    return np.clip((a.astype(np.float32)+1150)*255/1500,0,255).round().astype(np.uint8)


if __name__=='__main__':
    import sys,time
    audit='--audit' in sys.argv
    records=list(csv.DictReader(open('audit/manifest.csv' if audit else 'split.csv')))
    assert len(records)==len(set(r['patient_id'] for r in records))==(10 if audit else 32)
    for row in records:
        pid=row['patient_id']
        folder=Path('audit' if audit else 'cohort')/pid
        if audit:
            assert pid not in {r['patient_id'] for r in csv.DictReader(open('split.csv'))}
            row["group"]="audit"
            for _ in range(90):
                if (folder/'image.nii.gz').exists():
                    break
                time.sleep(2)
        cache=Path('.runtime')/'auto'/pid
        cache.mkdir(parents=True,exist_ok=True)
        ct=read_ct(folder/'image.nii.gz')
        counts=read_ct(folder/'mask_annotation_count.nii.gz')
        assert ct.IsSameImageGeometryAs(counts)
        ref=sitk.GetArrayViewFromImage(counts)>=3
        np.save(cache/'ct.npy',window(sitk.GetArrayViewFromImage(ct)))
        np.save(cache/'ref.npy',np.array(np.where(ref),dtype=np.int32))
        print(pid, row['group'],ref.any((1,2)).sum(),flush=True)

