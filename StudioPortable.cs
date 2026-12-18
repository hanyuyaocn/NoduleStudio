// Windows x64 portable launcher. The appended ZIP has absolute offsets.
using System;
using System.IO;
using System.Diagnostics;
using System.IO.Compression;
using System.Windows.Forms;
using System.Threading;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
class Portable {
 [STAThread] static int Main(string[] args) {
  Application.EnableVisualStyles();
  bool check=args.Length==1 && args[0]=="--extract-only";
  string path=Assembly.GetExecutingAssembly().Location;
  string parent=Path.GetDirectoryName(path);
  string dest=Path.Combine(parent,"NoduleStudio4-Local");
  string temp=null;
  try {
   if(path.StartsWith(@"\\") || new DriveInfo(Path.GetPathRoot(path)).DriveType!=DriveType.Fixed || path.StartsWith("C:",StringComparison.OrdinalIgnoreCase))
    throw new IOException("请把程序放在 D 盘等本地非系统盘的可写文件夹，再双击运行。");
   using(var gate=new Mutex(false,@"Local\NoduleStudio4_Extractor")) {
    if(!gate.WaitOne(0))throw new IOException("程序正在准备文件，请稍候。");
    try {
     using(var zip=ZipFile.OpenRead(path)){
      var hash=zip.GetEntry("Files.sha256");
      if(hash==null)throw new InvalidDataException();
      string manifest;
      using(var sr=new StreamReader(hash.Open()))manifest=sr.ReadToEnd();
      string stamp=Path.Combine(dest,"Files.sha256");
      if(!Directory.Exists(dest)){
       temp=dest;
       Directory.CreateDirectory(temp);
       using(var form=new Form()){
        form.Text="Nodule Studio 4    /    首次启动 · 正在本地解包";
        form.Width=480;form.Height=104;form.StartPosition=FormStartPosition.CenterScreen;
        form.ControlBox=false;
        var bar=new ProgressBar{Dock=DockStyle.Fill,Maximum=zip.Entries.Count};
        form.Controls.Add(bar);
        if(!check)form.Show();
        foreach(var e in zip.Entries){
         string file=Path.GetFullPath(Path.Combine(temp,e.FullName));
         if(!file.StartsWith(temp+Path.DirectorySeparatorChar,StringComparison.OrdinalIgnoreCase))throw new InvalidDataException();
         Directory.CreateDirectory(Path.GetDirectoryName(file));
         e.ExtractToFile(file,false);
         bar.Increment(1);
         if(!check)Application.DoEvents();
        }
       }
      }
      if(!File.Exists(stamp)||File.ReadAllText(stamp)!=manifest)
       throw new IOException("同名目录已存在，内容与此版本不同。请把 EXE 放入 D 盘的新文件夹后重试。");
      using(var sha=SHA256.Create()) {
       foreach(string line in manifest.Split(new[]{'\n'},StringSplitOptions.RemoveEmptyEntries)){
        string name=line.Substring(66).TrimEnd('\r');
        string f=Path.GetFullPath(Path.Combine(dest,name));
        if(!f.StartsWith(dest+Path.DirectorySeparatorChar,StringComparison.OrdinalIgnoreCase))throw new InvalidDataException();
        using(var input=File.OpenRead(f)){
         if(BitConverter.ToString(sha.ComputeHash(input)).Replace("-","").ToLowerInvariant()!=line.Substring(0,64))throw new IOException("文件校验失败，请在新的本地目录重试。"+name);
        }
       }
      }
     }
    }finally{gate.ReleaseMutex();}
   }
   if(!check){
    var start=new ProcessStartInfo(Path.Combine(dest,"NoduleStudio4.exe")){UseShellExecute=false,WorkingDirectory=dest};
    string work=Path.Combine(dest,"Temp");
    Directory.CreateDirectory(work);
    start.EnvironmentVariables["TEMP"]=work;start.EnvironmentVariables["TMP"]=work;
    Process.Start(start);
   }
   return 0;
  } catch(Exception ex) {
   if(check)Console.Error.WriteLine(ex.ToString());
   else MessageBox.Show(ex.Message,"Nodule Studio 4",MessageBoxButtons.OK,MessageBoxIcon.Error);
   return 1;
  }
 }
}
