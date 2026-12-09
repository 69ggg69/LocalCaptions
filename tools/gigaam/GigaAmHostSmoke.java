import org.localcaptions.ml.gigaam.GigaAmEngine;
import java.io.*;
import java.nio.*;
import java.nio.file.*;
import java.security.*;
import java.util.*;

/** Runs the exact Android Java engine on a local WAV; outputs technical JSON only. */
public final class GigaAmHostSmoke {
    private static String hash(int[] values)throws Exception {
        ByteBuffer b=ByteBuffer.allocate(values.length*4).order(ByteOrder.BIG_ENDIAN);for(int x:values)b.putInt(x);
        return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(b.array()));
    }
    private static float[] wav(Path path)throws Exception {
        byte[] bytes=Files.readAllBytes(path);ByteBuffer b=ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN);
        if(bytes.length<44||b.getInt(0)!=0x46464952||b.getInt(8)!=0x45564157)throw new IOException("Expected RIFF WAV");
        int offset=12,data=-1,count=0;boolean format=false;
        while(offset+8<=bytes.length){int id=b.getInt(offset),n=b.getInt(offset+4);if(n<0||offset+8L+n>bytes.length)throw new IOException("Truncated WAV");
            if(id==0x20746d66){if(n<16||b.getShort(offset+8)!=1||b.getShort(offset+10)!=1||b.getInt(offset+12)!=16000||b.getShort(offset+22)!=16)throw new IOException("Expected mono16k PCM16");format=true;}
            if(id==0x61746164){data=offset+8;count=n;}offset+=8+n+(n&1);
        }
        if(!format||data<0||(count&1)!=0)throw new IOException("Invalid PCM WAV");float[] pcm=new float[count/2];for(int i=0;i<pcm.length;i++)pcm[i]=b.getShort(data+i*2)/32768f;Arrays.fill(bytes,(byte)0);return pcm;
    }
    public static void main(String[] args)throws Exception {
        float[] pcm=wav(Path.of(args[1]));long load=System.nanoTime();ArrayList<Double> ms=new ArrayList<>();int partialUpdates=0,previous=0;
        boolean acknowledge=args.length>3&&args[3].equals("ack");
        ArrayList<Integer> allTokens=new ArrayList<>(),allFrames=new ArrayList<>();int maxPending=0;
        MessageDigest decodedHash=MessageDigest.getInstance("SHA-256");
        try(GigaAmEngine engine=new GigaAmEngine(new File(args[0]),2)){
            long loadMs=(System.nanoTime()-load)/1000000;GigaAmEngine.Output out=null;
            for(int p=0;p<pcm.length;p+=1600){long start=System.nanoTime();out=engine.accept(Arrays.copyOfRange(pcm,p,Math.min(p+1600,pcm.length)),false);ms.add((System.nanoTime()-start)/1e6);if(out.totalTokensEmitted>previous){partialUpdates++;previous=(int)out.totalTokensEmitted;}
                maxPending=Math.max(maxPending,out.tokens.length);
                if(acknowledge){int count=Math.max(0,out.tokens.length-1);for(int i=0;i<count;i++){allTokens.add(out.tokens[i]);allFrames.add(out.frames[i]);}
                    int removed=engine.acknowledgePrefix(count);if(removed!=(count==0?0:out.tokenEndChars[count-1]))throw new IllegalStateException("Ack length mismatch");
                    decodedHash.update(out.text.substring(0,removed).getBytes(java.nio.charset.StandardCharsets.UTF_8));}
            }
            long start=System.nanoTime();out=engine.accept(new float[0],true);ms.add((System.nanoTime()-start)/1e6);maxPending=Math.max(maxPending,out.tokens.length);
            for(int i=0;i<out.tokens.length;i++){allTokens.add(out.tokens[i]);allFrames.add(out.frames[i]);}
            decodedHash.update(out.text.getBytes(java.nio.charset.StandardCharsets.UTF_8));
            int[] tokenIds=allTokens.stream().mapToInt(Integer::intValue).toArray(),tokenFrames=allFrames.stream().mapToInt(Integer::intValue).toArray();
            double sum=ms.stream().mapToDouble(Double::doubleValue).sum();Collections.sort(ms);
            String result=String.format(Locale.ROOT,"{\"target\":\"desktopCPU\",\"androidValidated\":false,\"modelLoadMs\":%d,\"audioSeconds\":%.6f,\"inferenceMs\":%.3f,\"rtf\":%.6f,\"packetP95Ms\":%.3f,\"packetMaxMs\":%.3f,\"partialUpdates\":%d,\"tokenCount\":%d,\"tokenIdsSha256\":\"%s\",\"tokenFramesSha256\":\"%s\",\"transcriptStored\":false}",loadMs,pcm.length/16000.0,sum,sum/(pcm.length/16.0),ms.get((int)Math.floor((ms.size()-1)*.95)),ms.get(ms.size()-1),partialUpdates,tokenIds.length,hash(tokenIds),hash(tokenFrames));
            result=result.substring(0,result.length()-1)+",\"boundedAcknowledgements\":"+acknowledge+",\"maxPendingTokens\":"+maxPending+",\"decodedTextSha256\":\""+HexFormat.of().formatHex(decodedHash.digest())+"\"}";
            Files.writeString(Path.of(args[2]),result+"\n");System.out.println("GigaAM Java smoke complete; technical report written");
        }finally{Arrays.fill(pcm,0f);}
    }
}
