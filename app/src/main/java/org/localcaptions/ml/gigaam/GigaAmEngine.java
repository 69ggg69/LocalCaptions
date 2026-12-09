package org.localcaptions.ml.gigaam;

import ai.onnxruntime.*;
import java.io.*;
import java.nio.*;
import java.nio.charset.StandardCharsets;
import java.util.*;

/** Faithful single-stream CPU port of pinned GigaAM-v4 OnnxGigaAMStreaming.
 * No audio/text is written by this class. All tensors/results have explicit ownership. */
public final class GigaAmEngine implements AutoCloseable {
    private static final int FFT=320, HOP=160, MELS=64, DIM=768, HIDDEN=320, CHUNK=16;
    private final OrtEnvironment env=OrtEnvironment.getEnvironment();
    private final OrtSession front, encoder, decoder, joint;
    private final Spec frontSpec, encoderSpec, decoderSpec, jointSpec;
    private final float[] window, bank;
    private final String[] pieces;
    private final int[] pieceTypes;
    private final double[][] cos=new double[161][FFT], sin=new double[161][FFT];
    private float[] wave=new float[0];
    private final ArrayList<float[]> pending=new ArrayList<>();
    private float[][] frontState, encoderState;
    private long position, cacheValid;
    private int previous=-1, frameOffset;
    private float[] h=new float[HIDDEN], c=new float[HIDDEN], prediction, predictionH, predictionC;
    private final ArrayList<Integer> tokens=new ArrayList<>(), tokenFrames=new ArrayList<>();
    private boolean finished,closed,stripInitialSpace=true;
    private long emittedTokens;

    public static final class Output {
        public final String text;
        public final int[] tokens, frames, tokenEndChars;
        public final long totalTokensEmitted;
        public Output(String text,int[] tokens,int[] frames,int[] tokenEndChars,long totalTokensEmitted){
            this.text=text;this.tokens=tokens;this.frames=frames;this.tokenEndChars=tokenEndChars;this.totalTokensEmitted=totalTokensEmitted;
        }
    }
    private static final class Spec {
        String file; String[] names; long[][] shapes;
        Spec(DataInputStream in, boolean states)throws IOException{
            file=string(in);names=new String[in.readInt()];for(int i=0;i<names.length;i++)names[i]=string(in);
            shapes=new long[states?in.readInt():0][];
            for(int i=0;i<shapes.length;i++){shapes[i]=new long[in.readInt()];for(int j=0;j<shapes[i].length;j++)shapes[i][j]=in.readInt();}
        }
    }
    public GigaAmEngine(File directory,int threads)throws IOException,OrtException {
        if(threads<1 || threads>8)throw new IllegalArgumentException("threads must be 1..8");
        try(DataInputStream in=new DataInputStream(new BufferedInputStream(new FileInputStream(new File(directory,"gigaam-mobile.bin"))))){
            if(in.readInt()!=0x47494734 || in.readInt()!=1)throw new IOException("Unsupported GigaAM mobile metadata");
            window=floats(in);bank=floats(in);if(window.length!=FFT||bank.length!=161*MELS)throw new IOException("Invalid frontend constants");
            pieces=new String[in.readInt()];pieceTypes=new int[pieces.length];
            for(int i=0;i<pieces.length;i++){pieces[i]=string(in);pieceTypes[i]=in.readInt();}
            if(pieces.length!=1024)throw new IOException("Unexpected GigaAM vocabulary");
            for(int type:pieceTypes)if(type==3)throw new IOException("This pinned ledger requires a tokenizer without byte fallback");
            frontSpec=new Spec(in,true);encoderSpec=new Spec(in,true);decoderSpec=new Spec(in,false);jointSpec=new Spec(in,false);
        }
        OrtSession[] opened=new OrtSession[4];
        try(OrtSession.SessionOptions options=new OrtSession.SessionOptions()){
            options.setIntraOpNumThreads(threads);options.setInterOpNumThreads(1);
            options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
            Spec[] specs={frontSpec,encoderSpec,decoderSpec,jointSpec};
            for(int i=0;i<4;i++)opened[i]=env.createSession(new File(directory,specs[i].file).getAbsolutePath(),options);
        }catch(OrtException|RuntimeException error){for(OrtSession session:opened)if(session!=null)try{session.close();}catch(Exception ignored){}throw error;}
        front=opened[0];encoder=opened[1];decoder=opened[2];joint=opened[3];
        for(int k=0;k<161;k++)for(int n=0;n<FFT;n++){double a=2*Math.PI*k*n/FFT;cos[k][n]=Math.cos(a);sin[k][n]=Math.sin(a);}
        reset();
    }
    private static String string(DataInputStream in)throws IOException{int n=in.readInt();if(n<0||n>65536)throw new IOException("Invalid metadata string");byte[] b=new byte[n];in.readFully(b);return new String(b,StandardCharsets.UTF_8);}
    private static float[] floats(DataInputStream in)throws IOException{int n=in.readInt();if(n<0||n>1000000)throw new IOException("Invalid metadata tensor");float[] x=new float[n];for(int i=0;i<n;i++)x[i]=in.readFloat();return x;}
    private static int size(long[] shape){int n=1;for(long d:shape)n=Math.multiplyExact(n,Math.toIntExact(d));return n;}
    private static float[][] zeros(Spec spec){float[][] out=new float[spec.shapes.length][];for(int i=0;i<out.length;i++)out[i]=new float[size(spec.shapes[i])];return out;}
    public void reset(){
        wave=new float[0];pending.clear();frontState=zeros(frontSpec);encoderState=zeros(encoderSpec);position=cacheValid=0;
        previous=-1;frameOffset=0;h=new float[HIDDEN];c=new float[HIDDEN];prediction=predictionH=predictionC=null;
        tokens.clear();tokenFrames.clear();finished=false;stripInitialSpace=true;emittedTokens=0;
    }
    public Output accept(float[] pcm,boolean last)throws OrtException{
        if(closed)throw new IllegalStateException("GigaAM engine closed");
        if(finished)throw new IllegalStateException("GigaAM stream already finalized");
        int old=wave.length;wave=Arrays.copyOf(wave,old+pcm.length);System.arraycopy(pcm,0,wave,old,pcm.length);
        int frames=Math.max(0,(wave.length-FFT)/HOP+1);
        // Java division truncates toward zero: arrays shorter than FFT cannot form a frame.
        if(wave.length<FFT)frames=0;
        for(int t=0;t<frames;t++)pending.add(mel(wave,t*HOP));
        if(frames>0)wave=Arrays.copyOfRange(wave,frames*HOP,wave.length);
        int count=last?pending.size():pending.size()/CHUNK*CHUNK;
        if(count>0)encode(count);
        if(last)finished=true;
        return output();
    }
    /** Raw power DFT with the exact torchaudio periodic Hann and HTK filterbank exported upstream. */
    private float[] mel(float[] x,int offset){
        float[] powers=new float[161],features=new float[MELS];
        for(int k=0;k<161;k++){double re=0,im=0;for(int n=0;n<FFT;n++){float v=x[offset+n]*window[n];re+=v*cos[k][n];im-=v*sin[k][n];}powers[k]=(float)(re*re+im*im);}
        for(int m=0;m<MELS;m++){float sum=0;for(int k=0;k<161;k++)sum+=powers[k]*bank[k*MELS+m];features[m]=(float)Math.log(Math.max(1e-9f,Math.min(1e9f,sum)));}
        return features;
    }
    public float[] debugFeatures(float[] pcm){int n=pcm.length<FFT?0:(pcm.length-FFT)/HOP+1;float[] out=new float[MELS*n];for(int t=0;t<n;t++){float[] f=mel(pcm,t*HOP);for(int m=0;m<MELS;m++)out[m*n+t]=f[m];}return out;}
    private void encode(int count)throws OrtException{
        int physical=(count+CHUNK-1)/CHUNK*CHUNK;
        float[] mel=new float[MELS*physical];for(int t=0;t<count;t++)for(int m=0;m<MELS;m++)mel[m*physical+t]=pending.get(t)[m];pending.subList(0,count).clear();
        ArrayList<OnnxTensor> values=new ArrayList<>();
        try{
            values.add(f(mel,1,MELS,physical));values.add(l(count));
            for(int i=0;i<frontState.length;i++)values.add(f(frontState[i],frontSpec.shapes[i]));
            try(OrtSession.Result result=run(front,frontSpec,values)){
                float[] features=copy(result,0);long[] shape=((OnnxTensor)result.get(0)).getInfo().getShape();long valid=number(result,1);
                for(int i=0;i<frontState.length;i++)frontState[i]=copy(result,i+2);
                closeAll(values);values.clear();
                values.add(f(features,shape));values.add(l(valid));values.add(l(4));values.add(l(position));values.add(l(cacheValid));
                for(int i=0;i<encoderState.length;i++)values.add(f(encoderState[i],encoderSpec.shapes[i]));
                try(OrtSession.Result encoded=run(encoder,encoderSpec,values)){
                    float[] signal=copy(encoded,0);long[] encodedShape=((OnnxTensor)encoded.get(0)).getInfo().getShape();int length=(int)number(encoded,1);
                    position=number(encoded,2);cacheValid=number(encoded,3);
                    for(int i=0;i<encoderState.length;i++)encoderState[i]=copy(encoded,i+4);
                    decode(signal,Math.toIntExact(encodedShape[2]),length);
                }
            }
        }finally{closeAll(values);}
    }
    private void predict()throws OrtException{
        ArrayList<OnnxTensor> inputs=new ArrayList<>();
        try{
            inputs.add(OnnxTensor.createTensor(env,LongBuffer.wrap(new long[]{previous<0?pieces.length:previous}),new long[]{1,1}));
            inputs.add(f(h,1,1,HIDDEN));inputs.add(f(c,1,1,HIDDEN));
            try(OrtSession.Result result=run(decoder,decoderSpec,inputs)){prediction=copy(result,0);predictionH=copy(result,1);predictionC=copy(result,2);}
        }finally{closeAll(inputs);}
    }
    private void decode(float[] encoded,int physical,int valid)throws OrtException{
        int t=0,repeats=0;
        while(t<valid){
            if(prediction==null)predict();
            // Same greedy result as upstream's 8-frame blank skip, one frame per joint invocation.
            float[] frame=new float[DIM];for(int d=0;d<DIM;d++)frame[d]=encoded[d*physical+t];
            ArrayList<OnnxTensor> inputs=new ArrayList<>();int label=0;
            try{inputs.add(f(frame,1,DIM,1));inputs.add(f(prediction,1,HIDDEN,1));
                try(OrtSession.Result result=run(joint,jointSpec,inputs)){float[] logits=copy(result,0);for(int k=1;k<logits.length;k++)if(logits[k]>logits[label])label=k;}
            }finally{closeAll(inputs);}
            if(label==pieces.length){t++;repeats=0;}
            else{
                if(tokens.size()>=4096)throw new IllegalStateException("Unacknowledged GigaAM text exceeded the bounded ledger; publish and acknowledge prefixes");
                tokens.add(label);tokenFrames.add(frameOffset+t);emittedTokens++;previous=label;h=predictionH;c=predictionC;prediction=predictionH=predictionC=null;
                if(++repeats>=10){t++;repeats=0;}
            }
        }
        frameOffset+=valid;
    }
    private static final class Decoded {
        final String text;final int[] ends;final boolean hadCharacters;
        Decoded(String text,int[] ends,boolean hadCharacters){this.text=text;this.ends=ends;this.hadCharacters=hadCharacters;}
    }
    private Decoded decoded(int[] ids,boolean strip){
        StringBuilder text=new StringBuilder();int[] ends=new int[ids.length];boolean first=strip,hadCharacters=false;
        for(int i=0;i<ids.length;i++){
            int id=ids[i];if(id<0||id>=pieces.length)throw new IllegalArgumentException("Invalid token");
            String piece=pieceTypes[id]==1?"":pieceTypes[id]==2?" ⁇ ":pieces[id].replace('\u2581',' ');
            if(!piece.isEmpty()){
                hadCharacters=true;
                if(first){first=false;if(piece.charAt(0)==' ')piece=piece.substring(1);}
                text.append(piece);
            }
            ends[i]=text.length();
        }
        return new Decoded(text.toString(),ends,hadCharacters);
    }
    private Output output(){
        int[] ids=new int[tokens.size()],frames=new int[tokens.size()];for(int i=0;i<ids.length;i++){ids[i]=tokens.get(i);frames[i]=tokenFrames.get(i);}
        Decoded text=decoded(ids,stripInitialSpace);return new Output(text.text,ids,frames,text.ends,emittedTokens);
    }
    public String decodePieces(int[] ids){return decoded(ids,true).text;}
    public Output pendingOutput(){if(closed)throw new IllegalStateException("GigaAM engine closed");return output();}
    /** Drop only whole published tokens. Acoustic/RNNT state and absolute frame clock are untouched.
     * Returns UTF-16 characters removed from the current text ledger; a partly published token stays intact. */
    public int acknowledgePrefix(int count){
        if(closed)throw new IllegalStateException("GigaAM engine closed");
        if(count<0||count>tokens.size())throw new IllegalArgumentException("Invalid token acknowledgement");
        if(count==0)return 0;
        int[] prefix=new int[count];for(int i=0;i<count;i++)prefix[i]=tokens.get(i);
        Decoded removed=decoded(prefix,stripInitialSpace);
        if(removed.hadCharacters)stripInitialSpace=false;
        tokens.subList(0,count).clear();tokenFrames.subList(0,count).clear();
        return removed.text.length();
    }
    private OnnxTensor f(float[] x,long...shape)throws OrtException{return OnnxTensor.createTensor(env,FloatBuffer.wrap(x),shape);}
    private OnnxTensor l(long n)throws OrtException{return OnnxTensor.createTensor(env,LongBuffer.wrap(new long[]{n}),new long[]{1});}
    private static float[] copy(OrtSession.Result result,int index){FloatBuffer buf=((OnnxTensor)result.get(index)).getFloatBuffer();float[] x=new float[buf.remaining()];buf.get(x);return x;}
    private static long number(OrtSession.Result result,int index){return ((OnnxTensor)result.get(index)).getLongBuffer().get();}
    private static void closeAll(List<OnnxTensor> values){for(OnnxTensor value:values)value.close();}
    private static OrtSession.Result run(OrtSession session,Spec spec,List<OnnxTensor> values)throws OrtException{
        if(values.size()!=spec.names.length)throw new IllegalStateException("Tensor contract mismatch");
        Map<String,OnnxTensor> named=new LinkedHashMap<>();for(int i=0;i<values.size();i++)named.put(spec.names[i],values.get(i));return session.run(named);
    }
    @Override public void close()throws OrtException{if(closed)return;closed=true;OrtException first=null;for(OrtSession session:new OrtSession[]{joint,decoder,encoder,front})try{session.close();}catch(OrtException e){if(first==null)first=e;}if(first!=null)throw first;}
}
