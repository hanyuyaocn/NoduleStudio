"""Run from a clean, reviewed main checkout after bumping version.py."""
import hashlib, json, os, subprocess, sys
from pathlib import Path
from version import REPO, VERSION

def call(*args):
    return subprocess.check_output(args,text=True).strip()

def require(ok, reason):
    if not ok:
        raise SystemExit(reason)

os.chdir(Path(__file__).resolve().parent)
def clean_revision():
    require(call("git","branch","--show-current")=="main","Use main")
    require(not call("git","status","--porcelain"),"Review and commit source changes first")
    return call("git","rev-parse","HEAD")

rev=clean_revision()
require(call("gh","repo","view",REPO,"--json","visibility","--jq",".visibility")=="PRIVATE","Private repository required")
url="https://github.com/"+REPO+".git"
require(call("git","remote","get-url","--push","origin")==url,"Check origin")
tag="v"+VERSION
require(not call("git","ls-remote","--tags","origin","refs/tags/"+tag),"Version exists, increment VERSION")
subprocess.run([sys.executable,"-B","release_lite.py","--build"],check=True)
require(rev==clean_revision(),"Checkout changed during build")
exe=Path("Releases")/("NoduleStudioLite-"+VERSION+".exe")
sha=exe.with_suffix(".exe.sha256")
digest=hashlib.sha256(exe.read_bytes()).hexdigest()
require(sha.read_text().split()[0]==digest,"Checksum mismatch")
subprocess.run(["git","push","origin",rev+":refs/heads/main"],check=True)
subprocess.run(["gh","release","create",tag,str(exe),str(sha),"--repo",REPO,
    "--target",rev,"--latest","--title","Nodule Studio Lite "+VERSION,
    "--notes","Windows x64 · local research use only. Source revision "+rev+"\n\nSHA-256 "+digest],check=True)
release=json.loads(call("gh","api","repos/"+REPO+"/releases/tags/"+tag))
require(any(a["name"]==exe.name and a["digest"]=="sha256:"+digest for a in release["assets"]),"Check remote asset")
require(call("gh","api","repos/"+REPO+"/commits/"+tag,"--jq",".sha")==rev,"Check remote source tag")
print("Verified",release["html_url"])
if "--announce" in sys.argv:
    # Explicit opt-in. The bulletin repo must already exist; no code, binaries or tokens are copied.
    import base64
    feed=REPO+"-Updates"
    require(call("gh","repo","view",feed,"--json","visibility","--jq",".visibility")=="PUBLIC",
            "Create the separate public bulletin repository and its main branch first")
    endpoint="repos/"+feed+"/contents/latest.json"
    previous=call("gh","api",endpoint+"?ref=main","--jq",".sha")
    data=json.dumps({"tag_name":tag}).encode("ascii")
    call("gh","api","--method","PUT",endpoint,"-f","branch=main","-f","message=Version "+tag,
         "-f","sha="+previous,"-f","content="+base64.b64encode(data).decode("ascii"))
    print("Published version number",tag)
