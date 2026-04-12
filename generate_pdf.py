from fpdf import FPDF
from pathlib import Path


class PDF(FPDF):
    def header(self):
        self.set_font("Helvetica", "B", 10)
        self.set_text_color(120, 120, 120)
        self.cell(0, 10, "Grad-CAM: How It Works", align="R")
        self.ln(4)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "", 9)
        self.set_text_color(150, 150, 150)
        self.cell(0, 10, f"Page {self.page_no()}", align="C")

    def title_page(self):
        self.add_page()
        self.ln(30)
        self.set_font("Helvetica", "B", 28)
        self.set_text_color(30, 30, 30)
        self.cell(0, 14, "Grad-CAM", align="C")
        self.ln(12)
        self.set_font("Helvetica", "", 14)
        self.set_text_color(80, 80, 80)
        self.cell(0, 10, "A plain-language walkthrough of the implementation", align="C")
        self.ln(8)
        self.set_font("Helvetica", "", 11)
        self.set_text_color(130, 130, 130)
        self.cell(0, 8, "Based on Selvaraju et al., ICCV 2017", align="C")
        self.ln(40)
        self.set_font("Helvetica", "", 11)
        self.set_text_color(100, 100, 100)
        self.cell(0, 8, "lime_grad repository", align="C")

    def section_title(self, text):
        self.ln(10)
        self.set_font("Helvetica", "B", 14)
        self.set_text_color(30, 100, 180)
        self.cell(0, 12, text)
        self.ln(4)
        self.set_draw_color(30, 100, 180)
        self.set_line_width(0.5)
        self.line(self.get_x(), self.get_y(), self.get_x() + 170, self.get_y())
        self.ln(8)

    def sub_title(self, text):
        self.ln(8)
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(50, 50, 50)
        self.cell(0, 10, text)
        self.ln(6)

    def body_text(self, text):
        self.set_font("Helvetica", "", 11)
        self.set_text_color(50, 50, 50)
        self.set_x(self.l_margin)
        self.multi_cell(174, 7, text)
        self.ln(2)

    def code_block(self, text):
        self.set_fill_color(240, 244, 248)
        self.set_draw_color(200, 210, 220)
        self.set_line_width(0.3)
        x = self.get_x()
        y = self.get_y()
        lines = text.strip().split("\n")
        line_h = 6
        block_h = len(lines) * line_h + 8
        self.rect(x, y, 175, block_h, style="FD")
        self.set_font("Courier", "", 9)
        self.set_text_color(30, 30, 30)
        self.set_xy(x + 4, y + 4)
        for line in lines:
            self.cell(0, line_h, line)
            self.ln(line_h)
        self.ln(4)

    def bullet(self, text):
        self.set_font("Helvetica", "", 11)
        self.set_text_color(50, 50, 50)
        self.set_x(self.l_margin + 4)
        self.cell(6, 7, chr(149))
        self.multi_cell(164, 7, text)

    def info_box(self, label, text):
        self.ln(3)
        self.set_fill_color(230, 245, 255)
        self.set_draw_color(100, 170, 230)
        self.set_line_width(0.4)
        x = self.get_x()
        y = self.get_y()
        lines_approx = len(text) // 80 + 2
        box_h = lines_approx * 7 + 10
        self.rect(x, y, 175, box_h, style="FD")
        self.set_font("Helvetica", "B", 10)
        self.set_text_color(30, 80, 160)
        self.set_xy(x + 4, y + 4)
        self.cell(0, 6, label)
        self.ln(6)
        self.set_font("Helvetica", "", 10)
        self.set_text_color(40, 40, 40)
        self.set_x(x + 4)
        self.multi_cell(165, 6, text)
        self.ln(4)


def build():
    pdf = PDF()
    pdf.set_margins(18, 18, 18)
    pdf.set_auto_page_break(auto=True, margin=20)

    pdf.title_page()

    # Page 2: What is Grad-CAM
    pdf.add_page()
    pdf.section_title("What is Grad-CAM and Why Does It Matter?")

    pdf.body_text(
        "When a neural network looks at a photo and says \"that is a dog\", it gives you "
        "a single number as its answer. That number tells you nothing about which part of "
        "the image actually made the model confident. Was it the fur? The ears? Some "
        "texture in the background?"
    )
    pdf.body_text(
        "Grad-CAM answers that question. It produces a heatmap that highlights the regions "
        "of the image that mattered most for a particular prediction. Hot regions (red/yellow) "
        "are where the model was paying attention. Cool regions (blue) were mostly ignored."
    )
    pdf.body_text(
        "This is useful for debugging models, building trust with stakeholders, and catching "
        "cases where a model is right for the wrong reasons."
    )

    pdf.info_box(
        "Paper reference",
        "Selvaraju et al. \"Grad-CAM: Visual Explanations from Deep Networks via "
        "Gradient-based Localization\", ICCV 2017. The implementation in this repo "
        "follows the paper equations directly."
    )

    pdf.section_title("The Core Idea in Plain English")

    pdf.body_text(
        "A convolutional neural network learns to detect features across space. By the "
        "time you reach the last convolutional layer, each of the hundreds of channels "
        "in that layer responds to a specific kind of feature: one channel might fire "
        "for fur, another for pointy shapes, another for eyes."
    )
    pdf.body_text(
        "Grad-CAM asks a simple question for each of those channels: if I increase the "
        "activation in this channel, does the score for my target class go up or down? "
        "Channels that push the score up are important. Channels that do nothing are not."
    )
    pdf.body_text(
        "Once we know which channels matter and how much, we combine the spatial maps "
        "from those channels into a single heatmap. That heatmap tells us where in the "
        "image those important features were detected."
    )

    # Page 3: The math
    pdf.add_page()
    pdf.section_title("The Two Equations From the Paper")

    pdf.sub_title("Step 1: Compute the importance weight for each channel")

    pdf.body_text(
        "For a target class c and a feature map channel k, the importance weight is the "
        "average gradient of the class score over all spatial positions in that channel:"
    )
    pdf.code_block("alpha_k^c  =  (1 / Z)  *  sum_ij  ( d y^c / d A_ij^k )")
    pdf.body_text(
        "Here y^c is the raw class score before softmax, A_ij^k is the activation at "
        "position (i,j) in channel k, and Z is the total number of spatial positions. "
        "This is just a global average pool applied to the gradient tensor."
    )

    pdf.sub_title("Step 2: Combine channels into the final heatmap")

    pdf.body_text(
        "Multiply each channel's activation map by its importance weight, sum across "
        "all channels, and apply ReLU:"
    )
    pdf.code_block("L^c  =  ReLU( sum_k  alpha_k^c  *  A^k )")
    pdf.body_text(
        "The ReLU is important. It removes any channels that would decrease the class "
        "score, keeping only evidence that supports the target class. Without it the "
        "heatmap would mix positive and negative signals together."
    )

    pdf.info_box(
        "Why y^c before softmax?",
        "Using the pre-softmax logit means the gradient reflects how much that spatial "
        "region contributed to the raw score for that class, without interference from "
        "other classes competing in the softmax denominator. This keeps the explanation "
        "class-discriminative."
    )

    # Page 4: Code walkthrough
    pdf.add_page()
    pdf.section_title("How the Code Is Structured")

    pdf.body_text(
        "The implementation is split into three files. Each one has a single, clear job."
    )

    pdf.sub_title("hooks.py: Capturing activations and gradients")

    pdf.body_text(
        "PyTorch lets you attach hooks to any layer in a model. A forward hook runs "
        "after the layer computes its output. A backward hook runs when gradients flow "
        "back through that layer during backpropagation."
    )
    pdf.body_text(
        "The ActivationsAndGradients class registers both kinds of hooks on the target "
        "layer. After a forward pass and a backward pass, it holds the activation tensor "
        "and the gradient tensor from that layer, ready to be used by the Grad-CAM math."
    )
    pdf.code_block(
        "# Forward hook: save the layer output\n"
        "self.activations = output.detach()\n"
        "\n"
        "# Gradient hook: save the incoming gradient\n"
        "self.gradients = grad.detach()"
    )
    pdf.body_text(
        "One subtlety: gradients only flow back to a layer if its output tensor has "
        "requires_grad=True. The forward hook checks for this before registering the "
        "gradient hook. If the model is in eval mode with no_grad context, no gradients "
        "would be captured, so the demo always runs outside of torch.no_grad."
    )

    pdf.sub_title("gradcam.py: Putting the math together")

    pdf.body_text(
        "The GradCAM class takes a model and a target layer name. On each call it runs "
        "a full forward pass, picks the target class score, calls backward, and then "
        "reads the activations and gradients from the hooks to compute the heatmap."
    )
    pdf.code_block(
        "# Global average pool the gradients\n"
        "weights = gradients.mean(dim=(2, 3), keepdim=True)\n"
        "\n"
        "# Weighted sum of activations + ReLU\n"
        "cam = torch.relu((weights * activations).sum(dim=1, keepdim=True))\n"
        "\n"
        "# Upsample to match the input image size\n"
        "cam = F.interpolate(cam, size=input_tensor.shape[-2:], mode='bilinear')"
    )
    pdf.body_text(
        "After computing the heatmap, it is normalized to the range [0, 1] per image in "
        "the batch. This makes the overlay look consistent regardless of the raw magnitude "
        "of the activations."
    )

    # Page 5: visualize + demo
    pdf.add_page()
    pdf.section_title("Visualization and the CLI Demo")

    pdf.sub_title("visualize.py: Turning a heatmap into an image")

    pdf.body_text(
        "The raw Grad-CAM output is a single-channel float tensor. To overlay it on the "
        "original photo, three things happen:"
    )
    pdf.bullet("The heatmap is colorized using the jet colormap (blue = low, red = high).")
    pdf.ln(2)
    pdf.bullet("The colorized heatmap is blended with the original image at a configurable alpha.")
    pdf.ln(2)
    pdf.bullet("The result is saved as a JPEG.")
    pdf.ln(4)

    pdf.body_text(
        "Images are preprocessed using the standard ImageNet pipeline: resize, center "
        "crop to 224x224, convert to tensor, normalize with ImageNet mean and standard "
        "deviation. This is the same preprocessing the pretrained models expect."
    )

    pdf.sub_title("demo.py: Running it from the command line")

    pdf.body_text("Three models are preconfigured with their best target layers:")

    pdf.code_block(
        "alexnet   ->  features.11   (last ReLU in the feature extractor)\n"
        "resnet50  ->  layer4.2      (last residual block)\n"
        "vgg16     ->  features.29   (last conv before the classifier)"
    )

    pdf.body_text("A basic run looks like this:")
    pdf.code_block(
        "python gradcam/demo.py \\\n"
        "  --image path/to/photo.jpg \\\n"
        "  --model resnet50 \\\n"
        "  --output result.jpg"
    )

    pdf.body_text(
        "To explain a specific class instead of the top prediction, pass --class-index "
        "with the ImageNet integer index. For example, class 208 is Labrador retriever "
        "and class 281 is tabby cat."
    )

    pdf.info_box(
        "Device support",
        "The demo auto-detects the best available device: CUDA GPU first, then Apple "
        "MPS (for M-series Macs), then CPU as a fallback. You can override this with "
        "--device cpu or --device mps."
    )

    # Page 6: Data flow diagram as text + what good output looks like
    pdf.add_page()
    pdf.section_title("End-to-End Data Flow")

    pdf.body_text(
        "Here is the full sequence from image on disk to heatmap on disk:"
    )

    steps = [
        ("1. Load image", "Pillow opens the file and converts it to RGB."),
        ("2. Preprocess", "Resize, center crop, normalize to ImageNet stats, add batch dim."),
        ("3. Register hooks", "Forward and gradient hooks attach to the target conv layer."),
        ("4. Forward pass", "Model computes logits. Hooks capture the layer activations."),
        ("5. Select class", "Either top-1 from argmax or the user-specified class index."),
        ("6. Backward pass", "Gradients of the class score flow back. Hooks capture them."),
        ("7. Compute weights", "Global average pool over the gradient tensor (spatial dims)."),
        ("8. Compute cam", "Weighted sum of activations, apply ReLU, normalize to [0,1]."),
        ("9. Upsample", "Bilinear interpolation from feature map size back to 224x224."),
        ("10. Overlay", "Jet colormap applied, alpha blended with original image, saved."),
    ]

    for label, desc in steps:
        pdf.set_font("Helvetica", "B", 10)
        pdf.set_text_color(30, 100, 180)
        pdf.cell(40, 7, label)
        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(50, 50, 50)
        pdf.multi_cell(134, 7, desc)

    pdf.ln(2)
    pdf.section_title("What Good Output Looks Like")

    pdf.body_text(
        "A good Grad-CAM result is class-discriminative. If you run it for class \"dog\" "
        "and then for class \"cat\" on the same image containing both animals, the hot "
        "regions should shift from one animal to the other."
    )
    pdf.body_text(
        "The heatmap will always be coarse because it comes from the last conv layer, "
        "which has low spatial resolution (7x7 for ResNet50). It is not a pixel mask. "
        "Think of it as a rough pointer, not a tight outline."
    )

    pdf.sub_title("Signs that something is wrong")
    pdf.bullet("Heatmap covers the whole image uniformly for every class.")
    pdf.ln(2)
    pdf.bullet("Heatmap is blank or nearly all zeros.")
    pdf.ln(2)
    pdf.bullet("Changing the class index barely changes the heatmap at all.")
    pdf.ln(2)
    pdf.bullet("Hot region is on background texture rather than the object.")
    pdf.ln(4)

    pdf.body_text(
        "The most common cause of a blank heatmap is running the model inside a "
        "torch.no_grad() block, which prevents gradients from being computed. The "
        "second most common cause is pointing the target layer at a layer that is "
        "not actually used in the forward pass for that model."
    )

    # Page 7: Limitations
    pdf.add_page()
    pdf.section_title("Known Limitations")

    pdf.body_text(
        "This implementation is intentionally focused on CNN image classifiers. A few "
        "things are out of scope:"
    )

    limits = [
        ("Vision transformers", "Grad-CAM assumes 4D convolutional feature maps. Transformer "
         "attention layers return 3D tensors and require a different method (e.g. Attention Rollout)."),
        ("Object detection and segmentation", "These models do not return a simple [batch, num_classes] "
         "logit tensor. Adapting Grad-CAM to them requires extra steps to select which output "
         "score to backpropagate through."),
        ("Multi-input models", "The GradCAM call path forwards one input tensor. Models that "
         "need both an image and a text prompt cannot be used without modifying the code."),
        ("Guided Grad-CAM", "This repo implements plain Grad-CAM. Guided Grad-CAM, which "
         "multiplies the Grad-CAM heatmap with guided backpropagation for finer-grained "
         "results, is not included."),
        ("Batch size > 1", "The math works for batches, but the demo is designed for a "
         "single image at a time. The class_indices.item() call in demo.py assumes a "
         "batch size of 1."),
    ]

    for title, desc in limits:
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_text_color(40, 40, 40)
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(174, 8, title)
        pdf.ln(2)
        pdf.set_font("Helvetica", "", 11)
        pdf.set_text_color(70, 70, 70)
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(174, 7, desc)
        pdf.ln(2)

    pdf.section_title("Quick Reference")

    pdf.code_block(
        "# Install\n"
        "pip install -r requirements.txt\n"
        "\n"
        "# Run with resnet50 (top-1 class)\n"
        "python gradcam/demo.py --image photo.jpg --model resnet50 --output out.jpg\n"
        "\n"
        "# Explain a specific class (281 = tabby cat)\n"
        "python gradcam/demo.py --image photo.jpg --model vgg16 --class-index 281\n"
        "\n"
        "# Use GradCAM directly in Python\n"
        "with GradCAM(model, 'layer4.2') as gc:\n"
        "    cam, class_idx, logits = gc(input_tensor)"
    )

    out = Path("/Users/adithyashetty/Desktop/lime_grad/gradcam_explained.pdf")
    pdf.output(str(out))
    print(f"Saved to {out}")


if __name__ == "__main__":
    build()
