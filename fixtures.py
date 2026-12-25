"""Extract only fixed public test fixtures into the ephemeral Pages build."""
import os, json, subprocess, tarfile, hashlib
rev = '70bb2e84b976b7e960aa89f1c648e09c59f894dd'
selection = {
 'nl_nl': ['10042455874761876908','1004717084892689357','10152288169439514825','1026022596464059538'],
 'en_us': ['1003119935936341070','10052240106321793346','10167324587744183095','10197164397713068203']
}
data = []
for locale, ids in selection.items():
    def source(name):
        path = os.path.join(os.environ.get('FLEURS','.'),locale+'-'+name.split('/')[-1])
        if 'FLEURS' not in os.environ:
            subprocess.run(['curl','-fsSL','--retry','3',f'https://huggingface.co/datasets/google/fleurs/resolve/{rev}/data/{locale}/{name}','-o',path],check=True)
        return path
    refs = {row[1]:row[3] for row in (line.split('\t') for line in open(source('test.tsv')))}
    with tarfile.open(source('audio/test.tar.gz')) as tar:
        for i in ids:
            name = i+'.wav'
            wav = tar.extractfile('test/'+name).read()
            open('site/'+name,'wb').write(wav)
            data.append(dict(id=i,language=locale[:2],reference=refs[name],sha256=hashlib.sha256(wav).hexdigest()))
json.dump(data,open('site/test.json','w'))
