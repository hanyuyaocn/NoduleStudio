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
    static readonly string Offline = Path.Combine(Root, ".NoduleStudio-offline");
    static readonly string Stamp = Path.Combine(Root, ".NoduleStudio-checked");
    static readonly string Later = Path.Combine(Root, ".NoduleStudio-later");
    public static bool Due(DateTime now,DateTime last,int hours) {
        return now<last || (now-last).TotalHours>=hours;
    }
    public static Release ParseBulletin(string json) {
        if(json.Length>524288)throw new InvalidDataException();
        var r=new JavaScriptSerializer().Deserialize<Release>(json);
        Version v;
        if(r==null || r.prerelease || r.draft || !Regex.IsMatch(r.tag_name??"",@"\Av[0-9]+\.[0-9]+\.[0-9]+\z") ||
           !Version.TryParse(r.tag_name.Substring(1),out v))throw new InvalidDataException();
        return new Release{tag_name=r.tag_name,body=r.body};
    }
    public class Asset {
        public string name {get;set;}
        public string state {get;set;}
        public string digest {get;set;}
        public long size {get;set;}
        public long id {get;set;}
    }
    public class Release {
        public string body {get;set;}
        public string tag_name {get;set;}
        public bool draft {get;set;}
        public bool prerelease {get;set;}
        public Asset[] assets {get;set;}
    }
    static HttpWebResponse Request(string path, bool binary) {
        var req=(HttpWebRequest)WebRequest.Create("https://api.github.com/repos/"+Repo+path);
        req.AllowAutoRedirect=false;
        req.UserAgent="NoduleStudio-Updates";
        req.Accept=binary ? "application/octet-stream" : "application/vnd.github+json";
        req.Timeout=binary?30000:12000;
        req.ReadWriteTimeout=req.Timeout;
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
    static Release Fetch() {
        using(var res=Request("/releases/latest",false)) {
            if(res.StatusCode!=HttpStatusCode.OK) throw new InvalidDataException();
            using(var sr=new StreamReader(res.GetResponseStream()))
                return new JavaScriptSerializer().Deserialize<Release>(sr.ReadToEnd());
        }
    }
    public static bool Allowed(Uri uri) {
        return uri.IsAbsoluteUri && uri.Scheme=="https" && uri.IsDefaultPort && uri.UserInfo=="" &&
            (uri.Host=="release-assets.githubusercontent.com" || uri.Host=="objects.githubusercontent.com");
    }
    static HttpWebResponse AssetStream(long id) {
        var res=Request("/releases/assets/"+id,true);
        if(res.StatusCode==HttpStatusCode.OK) return res;
        string target=res.Headers["Location"];
        res.Dispose();
        Uri uri;
        if (!Uri.TryCreate(target,UriKind.Absolute,out uri) || !Allowed(uri)) throw new InvalidDataException();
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
    static void Download(Asset a) {
        string final=Path.Combine(Root,a.name);
        string part=final+"."+Guid.NewGuid().ToString("N")+".part";
        if(File.Exists(final)) throw new IOException();
        try {
            using(var res=AssetStream(a.id))
            using(var f=new FileStream(part,FileMode.CreateNew,FileAccess.Write,FileShare.None)) {
                if(res.StatusCode!=HttpStatusCode.OK)throw new InvalidDataException();
                CopyVerified(res.GetResponseStream(),f,a);
            }
            File.Move(part,final);
        } finally { if(File.Exists(part)) File.Delete(part); }
    }
    static void Notice(string msg) {MessageBox.Show(msg,Title,MessageBoxButtons.OK,MessageBoxIcon.Information);}
    public static Form Prompt(string notes) {
        var f=new Form {Text="Nodule Studio Lite",StartPosition=FormStartPosition.CenterScreen,
            FormBorderStyle=FormBorderStyle.FixedDialog,MaximizeBox=false,MinimizeBox=false,
            Font=new Font("Microsoft YaHei UI",10),BackColor=Color.FromArgb(13,25,41),
            ForeColor=Color.White,AutoScaleMode=AutoScaleMode.Dpi};
        var body=(notes??"").Trim().Replace("\r\n","\n").Replace("\n","\r\n");
        var title=new Label {Text="发现新版本，是否安装？",Left=24,Top=22,Width=440,Height=38,
            Font=new Font(f.Font.FontFamily,15,FontStyle.Bold)};
        int h=body.Length==0?0:Math.Min(245,Math.Max(50,TextRenderer.MeasureText(body,
            f.Font,new Size(408,10000),TextFormatFlags.WordBreak|TextFormatFlags.NoPrefix).Height+16));
        var text=new TextBox {Left=26,Top=70,Width=432,Height=h,ReadOnly=true,Multiline=true,
            BorderStyle=BorderStyle.None,BackColor=f.BackColor,ForeColor=Color.FromArgb(201,218,235),
            ScrollBars=ScrollBars.Vertical,Text=body,TabStop=false,Visible=h>0};
        var no=new Button {Text="稍后",Left=238,Top=87+h,Width=104,Height=38,FlatStyle=FlatStyle.Flat,
            BackColor=Color.FromArgb(37,56,77),DialogResult=DialogResult.Cancel};
        var yes=new Button {Text="安装",Left=354,Top=87+h,Width=104,Height=38,FlatStyle=FlatStyle.Flat,
            BackColor=Color.FromArgb(85,222,200),ForeColor=f.BackColor,DialogResult=DialogResult.Yes};
        no.FlatAppearance.BorderSize=yes.FlatAppearance.BorderSize=0;
        f.ClientSize=new Size(484,148+h);
        f.Controls.AddRange(new Control[]{title,no,yes,text});
        f.CancelButton=no; f.ActiveControl=no;
        return f;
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
                File.WriteAllText(Stamp,Current);
                Release release=Fetch();
                string next=NewVersion(release);
                if(next==null) {if(!auto)Notice("已是最新版本。");return 0;}
                if(auto && File.Exists(Later) && File.ReadAllText(Later)==next &&
                   !Due(DateTime.UtcNow,File.GetLastWriteTimeUtc(Later),24))return 0;
                if(File.Exists(Path.Combine(Root,"NoduleStudioLite-"+next+".exe")) && auto)return 0;
                using(var prompt=Prompt(release.body)) {
                    if(prompt.ShowDialog()!=DialogResult.Yes) {
                        File.WriteAllText(Later,next);return 0;
                    }
                }
                interactive=true;
                Asset a=Select(release,next);
                using(var f=new Form()) {
                    f.Text="正在下载并校验 "+next; f.ControlBox=false;
                    f.StartPosition=FormStartPosition.CenterScreen;f.ClientSize=new Size(410,28);
                    f.Controls.Add(new ProgressBar{Dock=DockStyle.Fill,Style=ProgressBarStyle.Marquee});
                    Exception failure=null;
                    f.Shown+=async delegate {try {await Task.Run(()=>Download(a));}catch(Exception e){failure=e;}finally{f.Close();}};
                    f.ShowDialog();
                    if(failure!=null)throw failure;
                }
                Notice("SHA-256 校验通过。请保存当前工作后打开新文件。\n"+Path.Combine(Root,a.name));
            } catch(InvalidDataException) {if(interactive)Notice("版本或文件校验失败，未安装。");return 1;}
              catch(WebException) {if(interactive)Notice("暂时无法获取更新，请稍后重试。");return 1;}
              catch(Exception) {if(interactive)Notice("更新未完成。请检查目录写入权限、同名文件或本地配置。");return 1;}
            finally {gate.ReleaseMutex();}
        }
        return 0;
    }
}