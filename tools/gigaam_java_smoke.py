#!/usr/bin/env python3
"""Compile/run the exact Android Java GigaAM engine on a local WAV; optionally verify pinned upstream parity.
No transcript is printed, stored or uploaded. Requires a local official ORT Java1.32.0 JAR and JDK17+.
"""
import argparse,hashlib,json,pathlib,shutil,struct,subprocess,tempfile
ROOT=pathlib.Path(__file__).resolve().parents[1]
ORT_SHA256='5f14563a52ac9dd5166c18b18ce837fd7589d4834e76e4e552c7b053d4b0538c'

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--model-dir',type=pathlib.Path,default=ROOT/'experiments/gigaam-v4-160')
 p.add_argument('--wav',type=pathlib.Path,required=True);p.add_argument('--report',type=pathlib.Path,required=True)
 p.add_argument('--ort-jar',type=pathlib.Path,required=True)
 p.add_argument('--java',default='java');p.add_argument('--javac',default='javac')
 p.add_argument('--compare-upstream',action='store_true');p.add_argument('--ack-prefix',action='store_true');a=p.parse_args()
 with a.ort_jar.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==ORT_SHA256,'Unexpected ORT JAR SHA256'
 a.report.parent.mkdir(parents=True,exist_ok=True)
 with tempfile.TemporaryDirectory(prefix='gigaam-java-smoke-') as td:
  subprocess.run([a.javac,'--release','17','-cp',str(a.ort_jar),'-d',td,str(ROOT/'app/src/main/java/org/localcaptions/ml/gigaam/GigaAmEngine.java'),str(ROOT/'tools/gigaam/GigaAmHostSmoke.java')],check=True)
  subprocess.run([a.java,'-Xmx4g','-cp',str(a.ort_jar)+':'+td,'GigaAmHostSmoke',str(a.model_dir),str(a.wav),str(a.report),('ack' if a.ack_prefix else 'whole')],check=True)
 report=json.loads(a.report.read_text());report['upstreamRevision']='180301a192bb45bc2b2ca122e0d4aab24ffe7a96'
 if a.compare_upstream:
  import torch,soundfile as sf
  torch.set_num_threads(2)
  from gigaam_spike import upstream_module
  m=upstream_module();sessions,cfg=m.load_onnx(str(a.model_dir),'rnnt_dynamic',provider='CPUExecutionProvider',streaming=True,num_threads=2)
  stream=m.OnnxGigaAMStreaming(cfg,sessions,future_context_ms=160)
  x,sr=sf.read(a.wav,dtype='float32');assert sr==16000 and x.ndim==1
  for offset in range(0,len(x),1600):stream.transcribe_partial(torch.from_numpy(x[offset:offset+1600]))
  stream.flush();state=stream.decoder_states['e2e']
  def digest(values):return hashlib.sha256(struct.pack('>'+str(len(values))+'i',*values)).hexdigest()
  report['allTokenIdsEqualPinnedUpstream']=digest(state.tokens)==report['tokenIdsSha256']
  report['allEmissionFramesEqualPinnedUpstream']=digest(state.frames)==report['tokenFramesSha256']
  expected_text=stream._decoders['e2e'][1].tokenizer.decode(state.tokens)
  report['decodedTextEqualPinnedUpstream']=hashlib.sha256(expected_text.encode('utf-8')).hexdigest()==report['decodedTextSha256']
  assert report['allTokenIdsEqualPinnedUpstream'] and report['allEmissionFramesEqualPinnedUpstream'] and report['decodedTextEqualPinnedUpstream'],'Actual token/frame parity failed'
 a.report.write_text(json.dumps(report,indent=2)+'\n');print('PASS: GigaAM Java technical smoke'+(' + exact upstream token/frame parity' if a.compare_upstream else ''))
if __name__=='__main__':main()
