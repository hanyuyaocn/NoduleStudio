// Separate Windows helper. No access to the viewer's state or image paths.
// Build injects the fixed repository and the same version as the viewer.
using System;
using System.IO;
using System.Net;
using System.Text;
using System.Security.Cryptography;
using System.Text.RegularExpressions;
using System.Web.Script.Serialization;
using System.Windows.Forms;
using System.Drawing;
using System.Threading;
using System.Threading.Tasks;

class UpdateCheck {
    const string Repo = "@REPO@";
    const string Current = "@VERSION@";
    const string Title = "Nodule Studio Lite  ·  软件更新";
    static readonly string Root = Directory.GetParent(AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\')).FullName;
    static readonly string Config = Path.Combine(Root, ".NoduleStudio-updates");
    static readonly byte[] Entropy = Encoding.UTF8.GetBytes(Repo);
    public class Asset {
        public string name {get;set;}
        public string state {get;set;}
        public string digest {get;set;}
        public long size {get;set;}
        public long id {get;set;}
    }
    public class Release {
        public string tag_name {get;set;}
        public bool draft {get;set;}
        public bool prerelease {get;set;}
        public Asset[] assets {get;set;}
    }
    static string ReadKey() {
        var data = File.ReadAllBytes(Config);
        return Encoding.UTF8.GetString(ProtectedData.Unprotect(data, Entropy, DataProtectionScope.CurrentUser));
    }
    static void Store(string token) {
        var data=ProtectedData.Protect(Encoding.UTF8.GetBytes(token),Entropy,DataProtectionScope.CurrentUser);
        File.WriteAllBytes(Config, data);
    }
    static HttpWebResponse Request(string path, string token, bool binary) {
        var req=(HttpWebRequest)WebRequest.Create("https://api.github.com/repos/"+Repo+path);
        req.AllowAutoRedirect=false;
        req.UserAgent="NoduleStudio-Updates";
        req.Accept=binary ? "application/octet-stream" : "application/vnd.github+json";
        req.Timeout=binary?30000:12000;
        req.ReadWriteTimeout=req.Timeout;
        if(token.Length>0) req.Headers[HttpRequestHeader.Authorization]="Bearer "+token;
        return (HttpWebResponse)req.GetResponse();
    }
    public static string NewVersion(Release r) {
        if (r==null || r.draft || r.prerelease || !Regex.IsMatch(r.tag_name??"", @"\Av[0-9]+\.[0-9]+\.[0-9]+\z")) return null;
        Version v;
        if (!Version.TryParse(r.tag_name.Substring(1),out v) || v<=new Version(Current)) return null;
        return v.ToString();
    }
    public static Asset Select(Release r,string version) {
        foreach (var a in r.assets??new Asset[0])
            if(a.name=="NoduleStudioLite-"+version+".exe" && a.state=="uploaded" &&
               a.id>0 && a.size>0 && a.size<2147483648L &&
               Regex.IsMatch(a.digest??"",@"\Asha256:[0-9a-f]{64}\z")) return a;
        throw new InvalidDataException("缺少对应的安装包或 SHA-256 校验值。");
    }
    static Release Fetch(string token) {
        using(var res=Request("/releases/latest",token,false)) {
            if(res.StatusCode!=HttpStatusCode.OK) throw new InvalidDataException();
            using(var sr=new StreamReader(res.GetResponseStream()))
                return new JavaScriptSerializer().Deserialize<Release>(sr.ReadToEnd());
        }
    }
    public static bool Allowed(Uri uri) {
        return uri.IsAbsoluteUri && uri.Scheme=="https" && uri.IsDefaultPort && uri.UserInfo=="" &&
            (uri.Host=="release-assets.githubusercontent.com" || uri.Host=="objects.githubusercontent.com");
    }
    static HttpWebResponse AssetStream(long id,string key) {
        var res=Request("/releases/assets/"+id,key,true);
        if(res.StatusCode==HttpStatusCode.OK) return res;
        string target=res.Headers["Location"];
        res.Dispose();
        Uri uri;
        if (!Uri.TryCreate(target,UriKind.Absolute,out uri) || !Allowed(uri)) throw new InvalidDataException();
        // Never forward the Authorization header to the download host.
        var req=(HttpWebRequest)WebRequest.Create(uri);
        req.AllowAutoRedirect=false;
        req.Timeout=30000; req.ReadWriteTimeout=45000;
        return (HttpWebResponse)req.GetResponse();
    }
    public static void CopyVerified(Stream src,Stream dst,Asset a) {
        using(var sha=SHA256.Create()) {
            var buffer=new byte[131072];
            long count=0;
            int read;
            while((read=src.Read(buffer,0,buffer.Length))>0) {
                count+=read;
                if(count>a.size)throw new InvalidDataException();
                sha.TransformBlock(buffer,0,read,null,0);
                dst.Write(buffer,0,read);
            }
            sha.TransformFinalBlock(buffer,0,0);
            string digest="sha256:"+BitConverter.ToString(sha.Hash).Replace("-","").ToLowerInvariant();
            if(count!=a.size || digest!=a.digest)throw new InvalidDataException();
        }
    }
    static void Download(Asset a,string key) {
        string final=Path.Combine(Root,a.name);
        string part=final+"."+Guid.NewGuid().ToString("N")+".part";
        if(File.Exists(final)) throw new IOException();
        try {
            using(var res=AssetStream(a.id,key))
            using(var f=new FileStream(part,FileMode.CreateNew,FileAccess.Write,FileShare.None)) {
                if(res.StatusCode!=HttpStatusCode.OK)throw new InvalidDataException();
                CopyVerified(res.GetResponseStream(),f,a);
            }
            File.Move(part,final);
        } finally { if(File.Exists(part)) File.Delete(part); }
    }
    static void Notice(string msg) {MessageBox.Show(msg,Title,MessageBoxButtons.OK,MessageBoxIcon.Information);}
    static string Setup() {
        using(var f=new Form()) {
            f.Text=Title+"   "+Current; f.StartPosition=FormStartPosition.CenterScreen;
            f.FormBorderStyle=FormBorderStyle.FixedDialog; f.MaximizeBox=false; f.MinimizeBox=false;
            f.Font=new Font("Microsoft YaHei UI",10); f.ClientSize=new Size(570,264);
            var msg=new Label {Left=20,Top=16,Width=532,Height=119,
              Text="只查询 GitHub 上的 "+Repo+" 正式版。启用后在启动时及每 6 小时检查，不发送影像、标注或文件名。下载前会征得同意。\n\n私有仓库需使用你自己的 GitHub 细粒度令牌（仅此仓库，Contents 只读）。令牌由 Windows 当前账户加密保存在程序旁。"};
            var input=new TextBox {Left=20,Top=140,Width=530,UseSystemPasswordChar=true};
            var hint=new Label {Left=20,Top=172,Width=532,Height=34,Text=File.Exists(Config)?"已配置。留空可使用现有配置。关闭提醒将清除本地配置。":"目前离线。没有私有访问权限时可直接关闭窗口。"};
            var off=new Button {Left=20,Top=210,Width=148,Height=36,Text="关闭提醒并清除"};
            var cancel=new Button {Left=288,Top=210,Width=92,Height=36,Text="返回",DialogResult=DialogResult.Cancel};
            var check=new Button {Left=388,Top=210,Width=162,Height=36,Text="开启提醒并检查"};
            string result=null;
            off.Click+=delegate {if(File.Exists(Config))File.Delete(Config); f.Close();};
            check.Click+=delegate {
                string key=input.Text.Trim();
                if(key=="" && File.Exists(Config)) {
                    try {key=ReadKey();}catch {Notice("本地配置不可用，请重新输入或清除。");return;}
                }
                if(!Regex.IsMatch(key,@"\Agithub_pat_[A-Za-z0-9_]+\z")) {Notice("私有版需本人的 GitHub 细粒度只读令牌。也可返回继续离线使用。");return;}
                result=key;f.Close();
            };
            f.CancelButton=cancel;
            f.Controls.AddRange(new Control[]{msg,input,hint,off,cancel,check});
            f.ShowDialog();
            return result;
        }
    }
    [STAThread] static int Main(string[] args) {
        bool auto=args.Length==1 && args[0]=="--auto";
        if(auto && !File.Exists(Config))return 0;
        using(var gate=new Mutex(false,@"Local\NoduleStudioLiteUpdates")) {
            if(!gate.WaitOne(0))return 0;
            bool interactive=!auto;
            try {
                Application.EnableVisualStyles();
                ServicePointManager.SecurityProtocol=SecurityProtocolType.Tls12;
                string key=auto?ReadKey():Setup();
                if(key==null)return 0;
                Release release=Fetch(key);
                if(!auto) Store(key);
                string next=NewVersion(release);
                if(next==null) {if(!auto)Notice("提醒已启用，当前没有更新的正式版本。");return 0;}
                Asset a=Select(release,next);
                string prompt="当前版本 "+Current+"     新版本 "+next+"\n是否下载新版（"+(a.size/1000000)+" MB）？\n\n文件会保存到程序旁，校验后由你手动打开。旧版和当前工作都会保留。选择“否”可继续使用当前版本。";
                if(MessageBox.Show(prompt,Title,MessageBoxButtons.YesNo,MessageBoxIcon.Information,MessageBoxDefaultButton.Button2)!=DialogResult.Yes)return 0;
                interactive=true;
                using(var f=new Form()) {
                    f.Text="正在下载并校验 "+next; f.ControlBox=false;
                    f.StartPosition=FormStartPosition.CenterScreen;f.ClientSize=new Size(410,28);
                    f.Controls.Add(new ProgressBar{Dock=DockStyle.Fill,Style=ProgressBarStyle.Marquee});
                    Exception failure=null;
                    f.Shown+=async delegate {try {await Task.Run(()=>Download(a,key));}catch(Exception e){failure=e;}finally{f.Close();}};
                    f.ShowDialog();
                    if(failure!=null)throw failure;
                }
                Notice("SHA-256 校验通过。请保存当前工作后打开新文件。\n"+Path.Combine(Root,a.name));
            } catch(InvalidDataException) {if(interactive)Notice("版本或文件校验失败，未安装。");return 1;}
              catch(WebException) {if(interactive)Notice("GitHub 暂不可用。请检查网络、仓库访问权限、令牌与正式发布状态。离线分析可继续使用。");return 1;}
              catch(Exception) {if(interactive)Notice("更新未完成。请检查目录写入权限、同名文件或本地配置。");return 1;}
            finally {gate.ReleaseMutex();}
        }
        return 0;
    }
}
