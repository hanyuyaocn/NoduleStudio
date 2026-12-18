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
    static readonly string Offline = Path.Combine(Root, ".NoduleStudio-offline");
    static readonly string Stamp = Path.Combine(Root, ".NoduleStudio-checked");
    static readonly string Later = Path.Combine(Root, ".NoduleStudio-later");
    public static bool Due(DateTime now,DateTime last,int hours) {
        return now<last || (now-last).TotalHours>=hours;
    }
    public static Release ParseBulletin(string json) {
        if(json.Length>1024)throw new InvalidDataException();
        var r=new JavaScriptSerializer().Deserialize<Release>(json);
        Version v;
        if(r==null || r.prerelease || r.draft || !Regex.IsMatch(r.tag_name??"",@"\Av[0-9]+\.[0-9]+\.[0-9]+\z") ||
           !Version.TryParse(r.tag_name.Substring(1),out v))throw new InvalidDataException();
        return new Release{tag_name=r.tag_name};
    }
    static Release Bulletin() {
        var url="https://raw.githubusercontent.com/"+Repo+"-Updates/main/latest.json";
        var req=(HttpWebRequest)WebRequest.Create(url);
        req.UserAgent="NoduleStudio-Updates";
        req.AllowAutoRedirect=false;
        req.Timeout=10000;req.ReadWriteTimeout=10000;
        using(var res=(HttpWebResponse)req.GetResponse()){
            if(res.StatusCode!=HttpStatusCode.OK || res.ContentLength>1024)throw new InvalidDataException();
            using(var sr=new StreamReader(res.GetResponseStream())){
                char[] text=new char[1025];
                int n=sr.ReadBlock(text,0,text.Length);
                return ParseBulletin(new string(text,0,n));
            }
        }
    }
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
            f.Font=new Font("Microsoft YaHei UI",10); f.ClientSize=new Size(570,292);
            var msg=new Label {Left=20,Top=16,Width=532,Height=119,
              Text=(File.Exists(Offline)?"已关闭自动检查":"已开启自动检查")+"    /    当前版本 "+Current+"\n\n程序运行时每 12 小时最多检查一次 GitHub 版本公告。仅发现新版时提示，不发送影像、标注或文件名。可以选择稍后提醒。"};
            var advanced=new CheckBox {Left=20,Top=114,Width=532,Height=28,Checked=File.Exists(Config),Text="高级选项  ·  使用个人令牌直接检查私有仓库"};
            var input=new TextBox {Left=20,Top=148,Width=530,UseSystemPasswordChar=true,Enabled=advanced.Checked};
            advanced.CheckedChanged+=delegate {input.Enabled=advanced.Checked;};
            var hint=new Label {Left=20,Top=182,Width=532,Height=48,Text="普通提醒无需填写。私有下载需本人仅此仓库的 Contents 只读令牌，由 Windows 加密。关闭提醒会清除已存令牌。"};
            var off=new Button {Left=20,Top=240,Width=148,Height=36,Text="关闭联网检查"};
            var cancel=new Button {Left=288,Top=240,Width=92,Height=36,Text="返回",DialogResult=DialogResult.Cancel};
            var check=new Button {Left=388,Top=240,Width=162,Height=36,Text="开启并立即检查"};
            string result=null;
            off.Click+=delegate {
                try {File.WriteAllText(Offline,"off");File.Delete(Config);f.Close();}
                catch(IOException){Notice("保存失败，请检查目录权限。");}
                catch(UnauthorizedAccessException){Notice("当前目录不可写。");}
            };
            check.Click+=delegate {
                if(!advanced.Checked){ result="";f.Close();return; }
                string key=input.Text.Trim();
                if(key=="" && File.Exists(Config)) {
                    try {key=ReadKey();}catch {Notice("本地配置不可用，请重新输入或清除。");return;}
                }
                if(!Regex.IsMatch(key,@"\Agithub_pat_[A-Za-z0-9_]+\z")) {Notice("私有版需本人的 GitHub 细粒度只读令牌。也可返回继续离线使用。");return;}
                result=key;f.Close();
            };
            f.CancelButton=cancel;
            f.Controls.AddRange(new Control[]{advanced,msg,input,hint,off,cancel,check});
            f.ShowDialog();
            return result;
        }
    }
    [STAThread] static int Main(string[] args) {
        bool auto=args.Length==1 && args[0]=="--auto";
        if(auto && File.Exists(Offline))return 0;
        using(var gate=new Mutex(false,@"Local\NoduleStudioLiteUpdates")) {
            if(!gate.WaitOne(0))return 0;
            bool interactive=!auto;
            try {
                Application.EnableVisualStyles();
                ServicePointManager.SecurityProtocol=SecurityProtocolType.Tls12;
                if(auto && !Due(DateTime.UtcNow,File.GetLastWriteTimeUtc(Stamp),12))return 0;
                string key=auto?(File.Exists(Config)?ReadKey():""):Setup();
                if(key==null)return 0;
                if(!auto && key==""){File.Delete(Config);File.Delete(Offline);}
                File.WriteAllText(Stamp,Current);
                Release release=key==""?Bulletin():Fetch(key);
                if(!auto && key!=""){ Store(key);File.Delete(Offline); }
                string next=NewVersion(release);
                if(next==null) {if(!auto)Notice("提醒已启用，当前没有更新的正式版本。");return 0;}
                if(auto && File.Exists(Later) && File.ReadAllText(Later)==next &&
                   !Due(DateTime.UtcNow,File.GetLastWriteTimeUtc(Later),24))return 0;
                if(File.Exists(Path.Combine(Root,"NoduleStudioLite-"+next+".exe")) && auto)return 0;
                if(key=="") {
                    var choice=MessageBox.Show("发现新版本 "+next+"     当前版本 "+Current+
                        "\n\n现在打开 GitHub 发布页下载吗？私有下载需要访问权限。选择“否”将在 24 小时后再提醒。当前工作不受影响。",
                        Title,MessageBoxButtons.YesNo,MessageBoxIcon.Information,MessageBoxDefaultButton.Button2);
                    File.WriteAllText(Later,next);
                    if(choice==DialogResult.Yes){
                        interactive=true;
                        System.Diagnostics.Process.Start(new System.Diagnostics.ProcessStartInfo(
                            "https://github.com/"+Repo+"/releases/tag/v"+next){UseShellExecute=true});
                    }
                    return 0;
                }
                Asset a=Select(release,next);
                string prompt="当前版本 "+Current+"     新版本 "+next+"\n是否下载新版（"+(a.size/1000000)+" MB）？\n\n文件会保存到程序旁，校验后由你手动打开。旧版和当前工作都会保留。选择“否”可继续使用当前版本。";
                if(MessageBox.Show(prompt,Title,MessageBoxButtons.YesNo,MessageBoxIcon.Information,MessageBoxDefaultButton.Button2)!=DialogResult.Yes){File.WriteAllText(Later,next);return 0;}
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
              catch(WebException) {if(interactive)Notice("未能获取版本信息。请检查网络、公告文件 latest.json 是否已发布，或私有仓库权限。离线分析可继续使用。");return 1;}
              catch(Exception) {if(interactive)Notice("更新未完成。请检查目录写入权限、同名文件或本地配置。");return 1;}
            finally {gate.ReleaseMutex();}
        }
        return 0;
    }
}
