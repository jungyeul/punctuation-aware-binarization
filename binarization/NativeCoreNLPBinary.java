import java.io.*;
import java.nio.charset.StandardCharsets;
import java.util.*;
import edu.stanford.nlp.ling.CategoryWordTagFactory;
import edu.stanford.nlp.trees.*;
import edu.stanford.nlp.trees.international.pennchinese.*;
import edu.stanford.nlp.parser.lexparser.TreeBinarizer;

/** Stream native CoreNLP heads and inside-factored binaries, preserving originals. */
public class NativeCoreNLPBinary {
  static HeadFinder hf;
  static IdentityHashMap<Tree,Integer> inputIndices;
  static IdentityHashMap<Tree,int[]> outputSpans;
  static Map<String,Integer> originalHeads;
  static String key(String label,int left,int right) {return label+"\u0001"+left+":"+right;}
  static int[] remember(Tree t) {
    List<Tree> leaves=t.getLeaves();int left=inputIndices.get(leaves.get(0)),right=inputIndices.get(leaves.get(leaves.size()-1));
    if (!t.isLeaf()) {
      if (t.value().startsWith("@")) throw new IllegalArgumentException("Reserved native artificial prefix in original category");
      Tree terminal=t.headTerminal(hf);if (terminal==null) throw new IllegalStateException("No native head: "+t.value());
      originalHeads.put(key(t.value(),left,right),inputIndices.get(terminal));
      for (Tree c:t.children()) remember(c);
    }
    return new int[]{left,right};
  }
  static int cursor;
  static int[] spans(Tree t) {
    int[] s;
    if (t.isLeaf()) {cursor++;s=new int[]{cursor,cursor};}
    else {Tree[] cs=t.children();int[] a=spans(cs[0]);int[] b=a;for(int i=1;i<cs.length;i++)b=spans(cs[i]);s=new int[]{a[0],b[1]};}
    outputSpans.put(t,s);return s;
  }
  static String quote(String s) {
    StringBuilder out=new StringBuilder("\"");
    for(char c:s.toCharArray()) {
      switch(c) {case '\\':out.append("\\\\");break;case '"':out.append("\\\"");break;case '\n':out.append("\\n");break;case '\r':out.append("\\r");break;case '\t':out.append("\\t");break;default:if(c<32)out.append(String.format("\\u%04x",(int)c));else out.append(c);}
    }
    return out.append('"').toString();
  }
  static String encode(Tree t,String owner,Integer ownerHead) {
    int[] span=outputSpans.get(t);boolean artificial=t.value().startsWith("@");
    String category=artificial?owner:t.value();
    Integer head=artificial?ownerHead:originalHeads.get(key(t.value(),span[0],span[1]));
    if(head==null || head<span[0] || head>span[1])throw new IllegalStateException("Native head/yield mismatch: "+t.value());
    String label=artificial?"@BIN@"+category:t.value();StringBuilder out=new StringBuilder();
    out.append("{\"label\":").append(quote(label)).append(",\"artificial\":").append(artificial).append(",\"children\":[");
    Tree[] cs=t.children();
    if(t.isPreTerminal())out.append(span[0]);
    else for(int i=0;i<cs.length;i++){if(i>0)out.append(',');out.append(encode(cs[i],category,head));}
    out.append("],\"reduce_direction\":");
    if(!t.isPreTerminal() && cs.length==2)out.append(quote(head<=outputSpans.get(cs[0])[1]?"left":"right"));else out.append("null");
    return out.append('}').toString();
  }
  public static void main(String[] args)throws Exception {
    if(args.length!=1)throw new IllegalArgumentException("english or chinese required");
    TreebankLanguagePack tlp;
    if(args[0].equals("english")){hf=new CollinsHeadFinder();tlp=new PennTreebankLanguagePack();}
    else if(args[0].equals("chinese")){hf=new ChineseHeadFinder();tlp=new ChineseTreebankLanguagePack();}
    else throw new IllegalArgumentException("Unsupported native head finder");
    // Native inside factoring yields figure (b). CoreNLP's default outside
    // factoring has its own punctuation heuristic and is deliberately not used.
    TreeBinarizer binarizer=new TreeBinarizer(hf,tlp,true,false,0,false,false,0.0,false,true,true);
    BufferedReader input=new BufferedReader(new InputStreamReader(System.in,StandardCharsets.UTF_8));
    for(String line;(line=input.readLine())!=null;){
      PennTreeReader reader=new PennTreeReader(new StringReader(line),new LabeledScoredTreeFactory(new CategoryWordTagFactory()),new TreeNormalizer());
      Tree original=reader.readTree();reader.close();inputIndices=new IdentityHashMap<>();originalHeads=new HashMap<>();
      List<Tree> leaves=original.getLeaves();for(int i=0;i<leaves.size();i++)inputIndices.put(leaves.get(i),i+1);
      remember(original);original.percolateHeads(hf);
      Tree binary=binarizer.transformTree(original);outputSpans=new IdentityHashMap<>();cursor=0;spans(binary);
      if(cursor!=leaves.size())throw new IllegalStateException("Native binarization changed token count");
      System.out.println(encode(binary,null,null));
    }
  }
}
