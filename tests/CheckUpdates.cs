using System;
using System.IO;
using System.Text;
class Test {
  static void Expect(bool ok) {if(!ok)throw new Exception("Check failed");}
  static void Main() {
    var now=DateTime.UtcNow;
    Expect(UpdateCheck.Due(now,now.AddHours(-12),12));
    Expect(!UpdateCheck.Due(now,now.AddHours(-11.9),12));
    Expect(!UpdateCheck.Due(now,now.AddHours(-23),24));
    Expect(UpdateCheck.Due(now,now.AddHours(-24),24));
    var ready=UpdateCheck.ParseBulletin("{\"tag_name\":\"v999.2.1\"}");
    Expect(UpdateCheck.NewVersion(ready)=="999.2.1");
    Expect(UpdateCheck.NewVersion(UpdateCheck.ParseBulletin(File.ReadAllText(@"Releases\latest.json")))==null);
    foreach(var input in new[]{"v9.0","v9.0.0-rc","v99.1.1/other","https://example.org"}) {
      try {UpdateCheck.ParseBulletin("{\"tag_name\":\""+input+"\"}"); throw new Exception("Invalid tag accepted");}
      catch(InvalidDataException){}
    }
    var r=new UpdateCheck.Release{tag_name="v999.1.0"};
    Expect(UpdateCheck.NewVersion(r)=="999.1.0");
    r.draft=true; Expect(UpdateCheck.NewVersion(r)==null);
    r.draft=false; r.prerelease=true; Expect(UpdateCheck.NewVersion(r)==null);
    r.prerelease=false;
    foreach(var tag in new[]{"v1.0.0","vfoo","v4.2.0","v999.0.0-rc","v999.0.0/../x"}) {
      r.tag_name=tag; Expect(UpdateCheck.NewVersion(r)==null);
    }
    Expect(UpdateCheck.Allowed(new Uri("https://release-assets.githubusercontent.com/example")));
    Expect(!UpdateCheck.Allowed(new Uri("http://release-assets.githubusercontent.com/example")));
    Expect(!UpdateCheck.Allowed(new Uri("https://release-assets.githubusercontent.com.example.org/a")));
    var a=new UpdateCheck.Asset{id=1,name="NoduleStudioLite-999.1.0.exe",size=3,state="uploaded",
      digest="sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"};
    r.assets=new[]{a};Expect(UpdateCheck.Select(r,"999.1.0")==a);
    var dst=new MemoryStream();
    UpdateCheck.CopyVerified(new MemoryStream(Encoding.ASCII.GetBytes("abc")),dst,a);
    Expect(dst.Length==3);
    foreach(var input in new[]{"ab","abcd","abc!" ,"abd"}) {
      try {
        UpdateCheck.CopyVerified(new MemoryStream(Encoding.ASCII.GetBytes(input)),Stream.Null,a);
        throw new Exception("Invalid download accepted");
      } catch(InvalidDataException){}
    }
    Console.WriteLine("Update policy and SHA-256 tests passed.");
  }
}
