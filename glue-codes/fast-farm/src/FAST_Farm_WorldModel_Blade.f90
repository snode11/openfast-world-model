! SPDX-License-Identifier: Apache-2.0
! One blade, SI units and radians. Station vectors use pitched root axes, with positions
! measured from the hub. Node vectors use ground axes. Azimuth includes the blade offset.
! Supply h=0 on blades outside the stiffness experiment. A linearization belongs to the
! same fixed model and operating point as its primal call. VJPs overwrite their outputs.
module FAST_Farm_WorldModel_Blade
   use, intrinsic :: iso_fortran_env, only: wp => real64
   use, intrinsic :: ieee_arithmetic, only: finite => ieee_is_finite
   implicit none
   private
   integer, parameter :: ns=49, nn=19, nm=5, ne=nm+1, nx=3*nm+4, nmove=nx+3
   real(wp), parameter :: z(3)=[0._wp,0._wp,1._wp], eye(3,3)=reshape( &
      [1._wp,0._wp,0._wp, 0._wp,1._wp,0._wp, 0._wp,0._wp,1._wp],[3,3])
   real(wp), parameter :: quarter(2,2)=reshape([0._wp,1._wp,-1._wp,0._wp],[2,2])
   public :: shortening_terms, vertical_shortening, yaw_geometry, rotate
   public :: BladeModel, blade_sizes, make_blade, MotionInput, MotionOutput, NodeInput, NodeOutput, LoadInput, LoadOutput
   public :: MotionLinearization, NodeLinearization, LoadLinearization
   public :: motion, motion_jvp, motion_vjp, node_positions, nodes, nodes_jvp, nodes_vjp, loads, loads_jvp, loads_vjp

   ! Lengths of the arrays that make_blade takes: hub, apex, s, weight, mass, principal, rigidity, zone,
   ! shape, slope, rotation, stiffness, dk, nodal, gradient, offset, span, twist, inward, outward, fit,
   ! rotary, stretch, bending, turning.
   integer, parameter :: blade_sizes(25) = [1,3,ns,ns,ns,ns,3*ns,ns, 3*nm*ns,2*nm*ns,3*nm*ns, &
      nm*nm,nm*nm,ns*ne,ns*nm, 3*ns,nn,nn,nn*ns,ns*nn, ne*ns, 9*ns,ns,4*ns,2*nm*ns]

   type BladeModel
      private
      real(wp) :: overhang=0
      real(wp) :: hub, tilt, cone, gravity, apex(3), spin(nm,nm)
      real(wp) :: s(ns), weight(ns), mass(ns), principal(ns), rigidity(3,ns)
      integer :: zone(ns)
      real(wp) :: shape(3,nm,ns), slope(2,nm,ns), rotation(3,nm,ns)
      real(wp) :: stiffness(nm,nm), dk(nm,nm), gradient(ns,nm)
      ! Shape functions of the element nodes at the stations, and the nodal values of a polynomial of
      ! the element order that is given at the stations. The first node is the clamped root.
      real(wp) :: nodal(ns,ne), fit(ne,ns)
      real(wp) :: offset(3,ns), span(nn), twist(nn), inward(nn,ns), outward(ns,nn)
      ! Rotary inertia per length in section axes without pre-twist, torsional stiffness per axial force,
      ! and the bending stiffness that acts on the change of the tangent along the span. turning holds
      ! that change, the x and y components, for every mode.
      real(wp) :: rotary(3,3,ns), stretch(ns), bending(2,2,ns), turning(2,nm,ns)
      ! Hessian of the modal coefficient of Omega*q', for the x and y components of the shaft axis.
      real(wp) :: shortening(nm,nm,nm,2)
      logical :: ready=.false.
   end type

   type MotionInput
      ! Flap 1, edge 1, flap 2, flap 3, edge 2. dv is the time derivative of v.
      real(wp) :: q(nm)=0, v(nm)=0, dv(nm)=0, omega=0, accel=0, pitch=0, pitch_rate=0
      real(wp) :: azimuth=0, rate_y=0, acc_y=0
   end type
   type MotionOutput
      real(wp) :: position(3,ns)=0, velocity(3,ns)=0, acceleration(3,ns)=0, bent(3,3,ns)=0
   end type
   type MotionLinearization
      private
      real(wp), allocatable :: jac(:,:,:)
   end type

   type NodeInput
      real(wp) :: position(3,ns)=0, velocity(3,ns)=0, bent(3,3,ns)=0, angle(ns)=0
      real(wp) :: pitch=0, azimuth=0, omega=0, pitch_rate=0, wind(3,nn)=0
      real(wp) :: yaw=0, rate_y=0
   end type
   type NodeOutput
      real(wp) :: position(3,nn)=0, velocity(3,nn)=0, relative(3,nn)=0, vx(nn)=0, vy(nn)=0, theta(nn)=0
   end type
   type NodeLinearization
      private
      real(wp) :: frame(3,3), rotation(3,3), slope(11,ns), normal(3,nn), tilt(nn)
      real(wp) :: dposition(3,nn,3), dvelocity(3,nn,3), dflow(3,nn), yaw_flow(3,nn)
      ! Offsets of the aerodynamic centers with their partials in bent, angle and pitch, and the angular
      ! velocity of the root axes with its partials in omega, pitch, pitch rate, azimuth and yaw rate.
      real(wp) :: center(3,ns), dcenter(3,11,ns), spin(3), dspin(3,5)
      logical :: valid=.false.
   end type

   type LoadInput
      ! load rows are normal, tangential and pitching densities in AeroDyn conventions.
      real(wp) :: position(3,ns)=0, acceleration(3,ns)=0, bent(3,3,ns)=0, angle(ns)=0
      real(wp) :: pitch=0, azimuth=0, h=0, load(3,nn)=0
      real(wp) :: q(nm)=0, omega=0, accel=0, pitch_rate=0
      real(wp) :: rate_y=0, acc_y=0
   end type
   ! moments, the static torsion and `physical` come from the loads outboard of each station. `myl` is
   ! the same component of the moment that BeamDyn reports, see node_levers.
   type LoadOutput
      real(wp) :: modal(nm)=0, torque=0, rigid_torque=0, moments(3,ns)=0, angle(ns)=0, myl=0, physical=0, vertical=0
   end type
   type Section
      ! Columns of the local derivatives: bent (column major), angle, pitch, three densities.
      real(wp) :: axes(3,3), da(9,11), wrench(6,14), rigid(14)
      real(wp) :: force(3), total(3), position(3), outer(3), moment(3), axis(3), dtorque
      real(wp) :: compliance(3,3), dh(3), turn(3,3), dturn(9,3), dangle(10)
      ! Inertia couple partials in bent, angle and the seven rigid motion inputs of root_rates.
      real(wp) :: gyro(3,17)
      ! Turn of the section about its tangent, with its partials in bent, angle and pitch.
      real(wp) :: spin, dspin(11)
   end type
   type LoadLinearization
      private
      type(Section), allocatable :: station(:)
      real(wp) :: up(3), arm_y(3), dvertical(2)
      real(wp) :: dg(3,2), inverse(nm,nm), drift(nm), my(3)
      real(wp) :: lever(ne,ns), carry(ns), arm(3,ne), push(3,ne), reported(3)
      ! Torsion drive per axial force of a section. Of bow_loads: the stiffness, the partial of the modal
      ! force in h, the modal force per outboard air force along the span and per spin of a section.
      real(wp) :: untwist(ns), hessian(nm,nm), dmodal(nm), bow(nm,ns), spun(nm,ns)
      integer :: index=0
   end type
contains
   ! Model from the values of its arrays, one after the other with the lengths blade_sizes. The
   ! attitude of the rotor, gravity and spin, the modal matrix of phi_i . (z cross phi_j), belong to
   ! the rotor equations and come from there.
   subroutine make_blade(values,tilt,cone,gravity,spin,m,message,overhang,moments)
      real(wp), optional, intent(in) :: overhang
      real(wp), optional, intent(out) :: moments(3)
      real(wp), intent(in) :: values(:), tilt, cone, gravity, spin(nm,nm)
      type(BladeModel), intent(out) :: m
      character(*), intent(out) :: message
      real(wp) :: zone(ns)
      integer :: part, last
      message = 'invalid blade data'
      if (size(values)/=sum(blade_sizes)) return
      if (.not.all(finite(values)).or..not.all(finite([tilt,cone,gravity])).or..not.all(finite(spin))) return
      m%tilt = tilt
      m%cone = cone
      m%gravity = gravity
      m%spin = spin
      part = 0
      last = 0
      m%hub = sum(next())
      m%apex = next()
      m%s = next()
      m%weight = next()
      m%mass = next()
      m%principal = next()
      m%rigidity = reshape(next(),shape(m%rigidity))
      zone = next()
      m%shape = reshape(next(),shape(m%shape))
      m%slope = reshape(next(),shape(m%slope))
      m%rotation = reshape(next(),shape(m%rotation))
      m%stiffness = reshape(next(),shape(m%stiffness))
      m%dk = reshape(next(),shape(m%dk))
      m%nodal = reshape(next(),shape(m%nodal))
      m%gradient = reshape(next(),shape(m%gradient))
      m%offset = reshape(next(),shape(m%offset))
      m%span = next()
      m%twist = next()
      m%inward = reshape(next(),shape(m%inward))
      m%outward = reshape(next(),shape(m%outward))
      m%fit = reshape(next(),shape(m%fit))
      m%rotary = reshape(next(),shape(m%rotary))
      m%stretch = next()
      m%bending = reshape(next(),shape(m%bending))
      m%turning = reshape(next(),shape(m%turning))
      if (any(m%s(2:)<=m%s(:ns-1)).or.any(m%span(2:)<=m%span(:nn-1)).or.any(m%weight<=0).or.any(m%mass<=0)) return
      if (any(m%rigidity<=0).or.any(m%stretch<=0).or.any(zone/=0.and.zone/=1).or.m%hub<=0) return
      do part=1,ns
         if (.not.(nonnegative(m%rotary(:,:,part)).and.nonnegative(m%bending(:,:,part)))) return
      end do
      if (present(overhang)) m%overhang = overhang
      if (present(moments)) then
         do part=0,2
            moments(part+1) = sum(m%weight*m%mass*(m%hub+m%s)**part)
         end do
      end if
      m%zone = nint(zone)
      call shortening_tensor(m)
      m%ready = .true.
      message = ''
   contains
      function next() result(a)
         real(wp), allocatable :: a(:)
         part = part+1
         a = values(last+1:last+blade_sizes(part))
         last = last+size(a)
      end function
   end subroutine

   ! D integrates the slope Gram matrix from the root: sigma = q^T D q/2.
   ! For c_i = (a cross phi_i)_z the kinetic term is Omega*A.q', with
   ! A = integral mu (sigma*c - (c.q)*D*q). Differentiate this same quadrature on both sides.
   subroutine shortening_tensor(m)
      type(BladeModel), intent(inout) :: m
      real(wp) :: d(nm,nm), prev(nm,nm), gram(nm,nm), c(nm,2)
      integer :: l,i,j,k
      d = 0
      prev = matmul(transpose(m%slope(:,:,1)),m%slope(:,:,1))
      m%shortening = 0
      do l=2,ns
         gram = matmul(transpose(m%slope(:,:,l)),m%slope(:,:,l))
         d = d+(m%s(l)-m%s(l-1))*(prev+gram)/2
         prev = gram
         c(:,1) = m%weight(l)*m%mass(l)*m%shape(2,:,l)
         c(:,2) = -m%weight(l)*m%mass(l)*m%shape(1,:,l)
         do k=1,nm
            do j=1,nm
               do i=1,nm
                  m%shortening(i,j,k,:) = m%shortening(i,j,k,:)+c(i,:)*d(j,k)-c(j,:)*d(i,k)-c(k,:)*d(i,j)
               end do
            end do
         end do
      end do
   end subroutine

   ! Inertial residuals of the blade and rotor. v and acc are q' and q'' in pitching axes.
   ! Jacobian columns: q, v, acc, Omega, Omega', pitch, pitch rate.
   pure subroutine shortening_terms(m,q,v,acc,omega,alpha,beta,rate,r,jac)
      type(BladeModel), intent(in) :: m
      real(wp), intent(in) :: q(nm),v(nm),acc(nm),omega,alpha,beta,rate
      real(wp), intent(out) :: r(ne),jac(ne,nx)
      real(wp) :: axis(3),h(nm,nm,nm),j(nm,nm),jb(nm,nm),jv(nm,nm),g(nm,nm),a(nm),ab(nm),drive(nm)
      integer :: k
      axis = shaft(m,beta)
      h = axis(1)*m%shortening(:,:,:,1)+axis(2)*m%shortening(:,:,:,2)
      j = 0
      jb = 0
      jv = 0
      do k=1,nm
         j = j+h(:,:,k)*q(k)
         jb = jb+(axis(1)*m%shortening(:,:,k,2)-axis(2)*m%shortening(:,:,k,1))*q(k)
         jv = jv+h(:,:,k)*v(k)
      end do
      a = matmul(j,q)/2
      ab = matmul(jb,q)/2
      g = j-transpose(j)
      drive = matmul(g,v)+rate*ab
      r(:nm) = alpha*a+omega*drive
      r(ne) = dot_product(a,acc)+dot_product(v,matmul(j,v)+rate*ab)

      do k=1,nm
         jac(:nm,k) = alpha*j(:,k)+omega*(jv(:,k)-matmul(v,h(:,:,k))+rate*jb(:,k))
      end do
      jac(ne,:nm) = matmul(acc,j)+matmul(v,jv+rate*jb)
      jac(:nm,nm+1:2*nm) = omega*g
      jac(ne,nm+1:2*nm) = matmul(j+transpose(j),v)+rate*ab
      jac(:nm,2*nm+1:3*nm) = 0
      jac(ne,2*nm+1:3*nm) = a
      jac(:,nx-3) = [drive,0._wp]
      jac(:,nx-2) = [a,0._wp]
      ! The transverse shaft direction has second pitch derivative -axis_xy.
      jac(:nm,nx-1) = alpha*ab+omega*(matmul(jb-transpose(jb),v)-rate*a)
      jac(ne,nx-1) = dot_product(ab,acc)+dot_product(v,matmul(jb,v)-rate*a)
      jac(:,nx) = [omega*ab,dot_product(v,ab)]
   end subroutine

   ! Symmetric up to rounding, without a negative diagonal entry or minor of order two.
   pure logical function nonnegative(a)
      real(wp), intent(in) :: a(:,:)
      real(wp) :: slack
      integer :: i, j
      slack = 1e-12_wp*maxval(abs(a))
      nonnegative = all(abs(a-transpose(a))<=slack)
      do j=1,size(a,2)
         do i=1,j
            nonnegative = nonnegative.and.a(j,j)>=0.and.a(i,j)**2<=a(i,i)*a(j,j)+slack*maxval(abs(a))
         end do
      end do
   end function

   pure function skew(x) result(a)
      real(wp), intent(in) :: x(3)
      real(wp) :: a(3,3)
      a(:,1) = [0._wp,x(3),-x(2)]
      a(:,2) = [-x(3),0._wp,x(1)]
      a(:,3) = [x(2),-x(1),0._wp]
   end function

   pure function outer_product(x,y) result(a)
      real(wp), intent(in) :: x(:), y(:)
      real(wp) :: a(size(x),size(y))
      integer :: j
      do j=1,size(y)
         a(:,j) = x*y(j)
      end do
   end function

   pure function flat(a) result(x)
      real(wp), intent(in) :: a(3,3)
      real(wp) :: x(9)
      x(1:3) = a(:,1)
      x(4:6) = a(:,2)
      x(7:9) = a(:,3)
   end function

   pure function square(x) result(a)
      real(wp), intent(in) :: x(9)
      real(wp) :: a(3,3)
      a(:,1) = x(1:3)
      a(:,2) = x(4:6)
      a(:,3) = x(7:9)
   end function

   pure function rotate(beta) result(a)
      real(wp), intent(in) :: beta
      real(wp) :: a(3,3)
      a(:,1) = [cos(beta),sin(beta),0._wp]
      a(:,2) = [-sin(beta),cos(beta),0._wp]
      a(:,3) = z
   end function

   pure function shaft(m,beta) result(a)
      type(BladeModel), intent(in) :: m
      real(wp), intent(in) :: beta
      real(wp) :: a(3)
      a = [cos(m%cone)*cos(beta),cos(m%cone)*sin(beta),sin(m%cone)]
   end function

   ! Columns of the unpitched coned frame in ground axes, and their azimuth derivative.
   subroutine frame(m,psi,f,df)
      type(BladeModel), intent(in) :: m
      real(wp), intent(in) :: psi
      real(wp), intent(out) :: f(3,3), df(3,3)
      real(wp) :: a(3), r(3)
      a = [cos(m%tilt),0._wp,sin(m%tilt)]
      r = [-sin(m%tilt)*cos(psi),-sin(psi),cos(m%tilt)*cos(psi)]
      f(:,1) = cos(m%cone)*a-sin(m%cone)*r
      f(:,2) = matmul(skew(r),a)
      f(:,3) = sin(m%cone)*a+cos(m%cone)*r
      df = matmul(skew(a),f)
   end subroutine

   ! Vertical direction and hub velocity per unit yaw rate in the pitched root frame.
   subroutine yaw_geometry(m,psi,beta,up,arm)
      type(BladeModel), intent(in) :: m
      real(wp), intent(in) :: psi,beta
      real(wp), intent(out) :: up(3),arm(3)
      real(wp) :: f(3,3),df(3,3)
      call frame(m,psi,f,df)
      up = matmul(rotate(beta),f(3,:))
      arm = m%overhang*matmul(skew(up),shaft(m,beta))
   end subroutine

   pure subroutine vertical_shortening(m,q,t,at,jt)
      type(BladeModel), intent(in) :: m
      real(wp), intent(in) :: q(nm),t(3)
      real(wp), intent(out) :: at(nm),jt(nm,nm)
      integer :: i
      jt = 0
      do i=1,nm
         jt = jt+q(i)*(t(1)*m%shortening(:,:,i,1)+t(2)*m%shortening(:,:,i,2))
      end do
      at = matmul(jt,q)/2
   end subroutine

   ! Angular velocity and acceleration with partials in beta, Omega, Omega', beta', psi, y', y''.
   subroutine root_rates(m,beta,omega,accel,rate,psi,r,dr,w,dw,up,arm,hub,dhub)
      type(BladeModel), intent(in) :: m
      real(wp), intent(in) :: beta,omega,accel,rate,psi,r,dr
      real(wp), intent(out) :: w(3,2),dw(3,2,7),up(3),arm(3)
      real(wp), optional, intent(out) :: hub(3,2),dhub(3,2,7)
      real(wp) :: a(3),b(3),spin(3),du(3,7),da(3,7),cross(3,3)
      integer :: k
      call yaw_geometry(m,psi,beta,up,arm)
      a = shaft(m,beta)
      b = matmul(skew(z),a)
      spin = omega*a-rate*z
      cross = skew(up)
      w(:,1) = spin+r*up
      w(:,2) = accel*a+omega*rate*b+dr*up+r*matmul(cross,spin)
      du = 0
      du(:,1) = matmul(skew(z),up)
      du(:,5) = -matmul(skew(a),up)
      dw = 0
      dw(:,1,1) = omega*b
      dw(:,2,1) = accel*b+omega*rate*matmul(skew(z),b)
      dw(:,1,2) = a
      dw(:,2,2) = rate*b
      dw(:,2,3) = a
      dw(:,1,4) = -z
      dw(:,2,4) = omega*b
      do k=1,7
         dw(:,2,k) = dw(:,2,k)+dr*du(:,k)+r*(matmul(skew(du(:,k)),spin)+matmul(cross,dw(:,1,k)))
         dw(:,1,k) = dw(:,1,k)+r*du(:,k)
      end do
      dw(:,1,6) = up
      dw(:,2,6) = matmul(cross,spin)
      dw(:,2,7) = up
      if (.not.present(hub)) return
      hub(:,1) = r*arm
      hub(:,2) = dr*arm+r*r*matmul(cross,arm)
      da = 0
      da(:,1) = matmul(skew(z),arm)
      da(:,5) = -matmul(skew(a),arm)
      dhub(:,1,:) = r*da
      dhub(:,1,6) = arm
      dhub(:,2,:) = dr*da+r*r*(matmul(cross,da)-matmul(skew(arm),du))
      dhub(:,2,6) = 2*r*matmul(cross,arm)
      dhub(:,2,7) = arm
   end subroutine

   ! The pitch rate is constant inside a driver interval. As in Physics,
   ! q' = v + rate*spin*q and q'' = dv + rate*spin*q'. The actual root frame
   ! rotates at omega*a - rate*z + yaw rate times up. Combining both terms retains the modal projection.
   subroutine motion(m,x,y,message,lin)
      type(BladeModel), intent(in) :: m
      type(MotionInput), intent(in) :: x
      type(MotionOutput), intent(out) :: y
      character(*), intent(out) :: message
      type(MotionLinearization), optional, intent(out) :: lin
      real(wp) :: u(nm,3), up(3), arm(3), w(3,3), centrifugal(3,3)
      real(wp) :: rates(3,2), drates(3,2,7), hub(3,2), dhub(3,2,7), rigid(7), shifts(3,2)
      real(wp) :: r(3,3), slopes(2,3), density(3), last(3), shortening(3), t(3), k, step
      real(wp) :: du(nm,3), dw(3,3), dalpha(3,3), dr(3,3), ds(2,3), dd(3), dt(3), db(3,3)
      real(wp) :: previous(3,nmove), integral(3,nmove), seed(nmove), rate
      integer :: j, i
      message = 'invalid blade motion input'
      if (.not.m%ready.or..not.all(finite([x%q,x%v,x%dv,x%omega,x%accel,x%pitch,x%pitch_rate,x%azimuth,x%rate_y,x%acc_y]))) return
      u(:,1) = x%q
      u(:,2) = x%v+x%pitch_rate*matmul(m%spin,x%q)
      u(:,3) = x%dv+x%pitch_rate*matmul(m%spin,u(:,2))
      call root_rates(m,x%pitch,x%omega,x%accel,x%pitch_rate,x%azimuth,x%rate_y,x%acc_y,rates,drates,up,arm,hub,dhub)
      w = skew(rates(:,1))
      centrifugal = skew(rates(:,2))+matmul(w,w)
      last = 0
      shortening = 0
      if (present(lin)) then
         allocate(lin%jac(18,nmove,ns))
         previous = 0
         integral = 0
      end if
      do j=1,ns
         step = (m%s(j)-m%s(max(1,j-1)))/2
         slopes = matmul(m%slope(:,:,j),u)
         density = [sum(slopes(:,1)**2)/2, sum(slopes(:,1)*slopes(:,2)), &
                    sum(slopes(:,2)**2+slopes(:,1)*slopes(:,3))]
         shortening = shortening+step*(density+last)
         last = density
         r = matmul(m%shape(:,:,j),u)
         r(3,:) = r(3,:)-shortening
         r(3,1) = r(3,1)+m%hub+m%s(j)
         y%position(:,j) = r(:,1)
         y%velocity(:,j) = r(:,2)+matmul(w,r(:,1))+hub(:,1)
         y%acceleration(:,j) = r(:,3)+2*matmul(w,r(:,2))+matmul(centrifugal,r(:,1))+hub(:,2)
         t = -matmul(skew(z),matmul(m%rotation(:,:,j),x%q))
         if (sum(t(:2)**2)>=1) then
            message = 'blade tangent outside bending domain'
            if (present(lin)) deallocate(lin%jac)
            return
         end if
         t(3) = sqrt(1-sum(t(:2)**2))
         k = 1/(1+t(3))
         y%bent(:,:,j) = eye
         y%bent(:2,:2,j) = eye(:2,:2)-k*outer_product(t(:2),t(:2))
         y%bent(:,3,j) = t
         y%bent(3,:2,j) = -t(:2)
         if (.not.present(lin)) cycle
         do i=1,nmove
            seed = 0
            seed(i) = 1
            rigid = seed([nx-1,nx-3,nx-2,nx,nx+1,nx+2,nx+3])
            rate = seed(nx)
            du(:,1) = seed(:nm)
            du(:,2) = seed(nm+1:2*nm)+matmul(m%spin,rate*x%q+x%pitch_rate*du(:,1))
            du(:,3) = seed(2*nm+1:3*nm)+matmul(m%spin,rate*u(:,2)+x%pitch_rate*du(:,2))
            dw = skew(matmul(drates(:,1,:),rigid))
            dalpha = skew(matmul(drates(:,2,:),rigid))
            shifts(:,1) = matmul(dhub(:,1,:),rigid)
            shifts(:,2) = matmul(dhub(:,2,:),rigid)
            ds = matmul(m%slope(:,:,j),du)
            dd = [sum(slopes(:,1)*ds(:,1)),sum(slopes(:,1)*ds(:,2)+slopes(:,2)*ds(:,1)), &
                  sum(2*slopes(:,2)*ds(:,2)+slopes(:,1)*ds(:,3)+slopes(:,3)*ds(:,1))]
            integral(:,i) = integral(:,i)+step*(dd+previous(:,i))
            previous(:,i) = dd
            dr = matmul(m%shape(:,:,j),du)
            dr(3,:) = dr(3,:)-integral(:,i)
            dt = -matmul(skew(z),matmul(m%rotation(:,:,j),du(:,1)))
            dt(3) = -sum(t(:2)*dt(:2))/t(3)
            db(:2,:2) = -k*(outer_product(dt(:2),t(:2))+outer_product(t(:2),dt(:2))) &
                         +k*dt(3)*(eye(:2,:2)-y%bent(:2,:2,j))
            db(:,3) = dt
            db(3,:2) = -dt(:2)
            lin%jac(:,i,j) = [dr(:,1), dr(:,2)+matmul(w,dr(:,1))+matmul(dw,r(:,1))+shifts(:,1), &
               dr(:,3)+2*(matmul(w,dr(:,2))+matmul(dw,r(:,2)))+matmul(centrifugal,dr(:,1)) &
               +matmul(dalpha+matmul(dw,w)+matmul(w,dw),r(:,1))+shifts(:,2),flat(db)]
         end do
      end do
      message = ''
   end subroutine

   subroutine motion_jvp(lin,x,y,message)
      type(MotionLinearization), intent(in) :: lin
      type(MotionInput), intent(in) :: x
      type(MotionOutput), intent(out) :: y
      character(*), intent(out) :: message
      real(wp) :: d(nmove), out(18)
      integer :: j
      message = 'invalid motion tangent'
      d = [x%q,x%v,x%dv,x%omega,x%accel,x%pitch,x%pitch_rate,x%azimuth,x%rate_y,x%acc_y]
      if (.not.allocated(lin%jac).or..not.all(finite(d))) return
      do j=1,ns
         out = matmul(lin%jac(:,:,j),d)
         y%position(:,j) = out(:3)
         y%velocity(:,j) = out(4:6)
         y%acceleration(:,j) = out(7:9)
         y%bent(:,:,j) = square(out(10:))
      end do
      message = ''
   end subroutine

   subroutine motion_vjp(lin,y,x,message)
      type(MotionLinearization), intent(in) :: lin
      type(MotionOutput), intent(in) :: y
      type(MotionInput), intent(out) :: x
      character(*), intent(out) :: message
      real(wp) :: d(nmove)
      integer :: j
      message = 'invalid motion adjoint'
      if (.not.allocated(lin%jac)) return
      d = 0
      do j=1,ns
         d = d+matmul([y%position(:,j),y%velocity(:,j),y%acceleration(:,j),flat(y%bent(:,:,j))],lin%jac(:,:,j))
      end do
      if (.not.all(finite(d))) return
      x = MotionInput(d(:nm),d(nm+1:2*nm),d(2*nm+1:3*nm),d(nx-3),d(nx-2),d(nx-1),d(nx), &
                      d(nx+1),d(nx+2),d(nx+3))
      message = ''
   end subroutine

   ! Turn of a section about the blade axis, given its axes in root axes. As in AeroDyn, the angle is
   ! that of the section y axis in axes that do not pitch, here after turning the section back by the
   ! pitch: atan2(-R12,R22) of R = rotate(-beta)*r*rotate(beta). d holds the partials in r and beta.
   subroutine section_angle(r,beta,angle,defined,d)
      real(wp), intent(in) :: r(3,3), beta
      real(wp), intent(out) :: angle
      logical, intent(out) :: defined
      real(wp), optional, intent(out) :: d(10)
      real(wp) :: y(2), grad(2), c, s, size
      c = cos(beta)
      s = sin(beta)
      y = c*r(:2,2)-s*r(:2,1)
      size = sum(y**2)
      angle = 0
      defined = finite(size).and.size>tiny(size)
      if (.not.defined) return
      angle = atan2(-c*y(1)-s*y(2),c*y(2)-s*y(1))
      if (.not.present(d)) return
      grad = [-y(2),y(1)]/size
      d = 0
      d(1:2) = -s*grad
      d(4:5) = c*grad
      d(10) = -1-dot_product(grad,s*r(:2,2)+c*r(:2,1))
   end subroutine

   ! Turn the bent section about its own tangent, which keeps the tangent, until it has the given section
   ! angle. That turn, spin, differs from the angle by the turning of the y axis in bending. AeroDyn's
   ! normal follows the x-z slope of the tangent in the unpitched frame. The columns of da, ds and dspin
   ! are bent, angle and pitch.
   subroutine geometry(bent,angle,beta,axes,slope,spin,message,da,ds,dspin)
      real(wp), intent(in) :: bent(3,3), angle, beta
      real(wp), intent(out) :: axes(3,3), slope, spin
      character(*), intent(out) :: message
      real(wp), optional, intent(out) :: da(9,11), ds(11), dspin(11)
      real(wp) :: t(3), rot(3,3), back(3,3), turned(3,3), grad(3), size
      real(wp) :: pitch(2,2), toward(2), aside(2), y(2), side(2), d(11)
      integer :: i, k
      message = 'undefined section angle or slope'
      ! The section y axis has the angle once its part along toward vanishes: y = toward.bent.pitch gives
      ! that part for the x and y axes before the turn.
      rot = rotate(beta)
      pitch = rot(:2,:2)
      toward = [cos(angle+beta),sin(angle+beta)]
      y = matmul(matmul(toward,bent(:2,:2)),pitch)
      size = sum(y**2)
      if (.not.finite(size)) return
      if (size<=tiny(size)) return
      spin = atan2(y(2),y(1))
      side = [-y(2),y(1)]/size
      rot = rotate(spin)
      axes = matmul(bent,rot)
      back = rotate(-beta)
      t = matmul(back,axes(:,3))
      size = t(1)**2+t(3)**2
      if (size<=tiny(size)) return
      slope = atan2(t(1),t(3))
      message = ''
      if (.not.present(da)) return
      aside = [-toward(2),toward(1)]
      d = 0
      do i=1,2
         d(3*i-2:3*i-1) = toward*dot_product(pitch(i,:),side)
      end do
      d(10) = dot_product(matmul(matmul(aside,bent(:2,:2)),pitch),side)
      d(11) = d(10)-1
      dspin = d
      turned = matmul(axes,skew(z))
      do i=1,3
         da(3*i-2:3*i,:) = outer_product(turned(:,i),d)
         do k=1,3
            da(3*i-2:3*i,3*k-2:3*k) = da(3*i-2:3*i,3*k-2:3*k)+rot(k,i)*eye
         end do
      end do
      grad = [t(3),0._wp,-t(1)]/size
      ds = matmul(matmul(grad,back),da(7:9,:))
      ds(11) = ds(11)+grad(1)*t(2)
   end subroutine

   ! The aerodynamic nodes are the aerodynamic centers, as in AeroDyn, not points of the blade axis.
   ! Position and velocity of the centers at the stations, along the pitched root axes. The velocity
   ! includes the turning of the root axes, but not the rates of the elastic rotations.
   subroutine centers(m,x,position,velocity,slope,message,lin)
      type(BladeModel), intent(in) :: m
      type(NodeInput), intent(in) :: x
      real(wp), intent(out) :: position(3,ns), velocity(3,ns), slope(ns)
      character(*), intent(out) :: message
      type(NodeLinearization), optional, intent(inout) :: lin
      real(wp) :: axes(3,3), da(9,11), spin(3), center(3), axis(3), turn, dturn(11)
      real(wp) :: up(3),arm(3)
      integer :: j, k
      call yaw_geometry(m,x%azimuth,x%pitch,up,arm)
      axis = shaft(m,x%pitch)
      spin = x%omega*axis-x%pitch_rate*z+x%rate_y*up
      do j=1,ns
         if (present(lin)) then
            call geometry(x%bent(:,:,j),x%angle(j),x%pitch,axes,slope(j),turn,message,da,lin%slope(:,j),dturn)
         else
            call geometry(x%bent(:,:,j),x%angle(j),x%pitch,axes,slope(j),turn,message)
         end if
         if (message/='') return
         center = matmul(axes,m%offset(:,j))
         position(:,j) = x%position(:,j)+center
         velocity(:,j) = x%velocity(:,j)+matmul(skew(spin),center)
         if (.not.present(lin)) cycle
         lin%center(:,j) = center
         do k=1,11
            lin%dcenter(:,k,j) = matmul(square(da(:,k)),m%offset(:,j))
         end do
      end do
      if (.not.present(lin)) return
      lin%spin = spin
      lin%dspin(:,1) = axis
      lin%dspin(:,2) = matmul(skew(z),spin)
      lin%dspin(:,4) = -x%rate_y*matmul(skew(axis),up)
      lin%dspin(:,5) = up
      lin%dspin(:,3) = -z
   end subroutine

   ! Positions of the aerodynamic nodes in ground axes, where the wind is sampled.
   subroutine node_positions(m,x,place,message)
      type(BladeModel), intent(in) :: m
      type(NodeInput), intent(in) :: x
      real(wp), intent(out) :: place(3,nn)
      character(*), intent(out) :: message
      real(wp) :: position(3,ns), velocity(3,ns), slope(ns), f(3,3), df(3,3)
      integer :: j
      call centers(m,x,position,velocity,slope,message)
      if (message/='') return
      call frame(m,x%azimuth,f,df)
      f = matmul(rotate(x%yaw),f)
      place = matmul(matmul(f,rotate(-x%pitch)),matmul(position,transpose(m%inward)))
      do j=1,nn
         place(:,j) = place(:,j)+matmul(rotate(x%yaw),m%apex)
      end do
   end subroutine

   ! Wind is a separate input, sampled at node_positions.
   subroutine nodes(m,x,y,message,lin)
      type(BladeModel), intent(in) :: m
      type(NodeInput), intent(in) :: x
      type(NodeOutput), intent(out) :: y
      character(*), intent(out) :: message
      type(NodeLinearization), optional, intent(out) :: lin
      real(wp) :: f(3,3), df(3,3), rotation(3,3), slope(ns), tilt(nn)
      real(wp) :: position(3,ns), velocity(3,ns), pos(3,nn), vel(3,nn), flow(3,nn), dir(3,3)
      integer :: j
      message = 'invalid node input'
      if (.not.m%ready.or..not.all(finite([x%angle,x%pitch,x%azimuth,x%omega,x%pitch_rate,x%yaw,x%rate_y]))) return
      if (.not.(all(finite(x%position)).and.all(finite(x%velocity)).and.all(finite(x%bent)).and.all(finite(x%wind)))) return
      call centers(m,x,position,velocity,slope,message,lin)
      if (message/='') return
      call frame(m,x%azimuth,f,df)
      f = matmul(rotate(x%yaw),f)
      rotation = matmul(f,rotate(-x%pitch))
      pos = matmul(position,transpose(m%inward))
      vel = matmul(velocity,transpose(m%inward))
      y%position = matmul(rotation,pos)
      do j=1,nn
         y%position(:,j) = y%position(:,j)+matmul(rotate(x%yaw),m%apex)
      end do
      y%velocity = matmul(rotation,vel)
      y%relative = x%wind-y%velocity
      flow = matmul(transpose(f),y%relative)
      tilt = matmul(m%inward,slope)
      y%vx = cos(tilt)*flow(1,:)-sin(tilt)*flow(3,:)
      y%vy = flow(2,:)
      y%theta = x%pitch+m%twist-matmul(m%inward,x%angle)
      if (.not.present(lin)) return
      lin%frame = f
      lin%rotation = rotation
      dir = -matmul(rotation,skew(z))
      lin%dposition(:,:,1) = matmul(dir,pos)
      lin%dvelocity(:,:,1) = matmul(dir,vel)
      lin%dposition(:,:,3) = matmul(skew(z),y%position)
      lin%dvelocity(:,:,3) = matmul(skew(z),y%velocity)
      lin%yaw_flow = matmul(transpose(matmul(skew(z),f)),y%relative)
      df = matmul(rotate(x%yaw),df)
      dir = matmul(df,rotate(-x%pitch))
      lin%dposition(:,:,2) = matmul(dir,pos)
      lin%dvelocity(:,:,2) = matmul(dir,vel)
      lin%dflow = matmul(transpose(df),y%relative)
      lin%normal(1,:) = cos(tilt)
      lin%normal(2,:) = 0
      lin%normal(3,:) = -sin(tilt)
      lin%tilt = -sin(tilt)*flow(1,:)-cos(tilt)*flow(3,:)
      lin%valid = .true.
   end subroutine

   ! With gradient, the derivative of the wind components (rows) in the node position, the wind
   ! also follows the moving nodes.
   subroutine nodes_jvp(m,lin,x,y,message,gradient)
      type(BladeModel), intent(in) :: m
      type(NodeLinearization), intent(in) :: lin
      type(NodeInput), intent(in) :: x
      type(NodeOutput), intent(out) :: y
      character(*), intent(out) :: message
      real(wp), optional, intent(in) :: gradient(3,3,nn)
      real(wp) :: flow(3,nn), slope(ns), position(3,ns), velocity(3,ns), d(11), center(3), turn(3,3)
      integer :: j
      message = 'invalid node tangent'
      if (.not.lin%valid.or..not.m%ready) return
      turn = skew(matmul(lin%dspin,[x%omega,x%pitch,x%pitch_rate,x%azimuth,x%rate_y]))
      do j=1,ns
         d = [flat(x%bent(:,:,j)),x%angle(j),x%pitch]
         slope(j) = dot_product(lin%slope(:,j),d)
         center = matmul(lin%dcenter(:,:,j),d)
         position(:,j) = x%position(:,j)+center
         velocity(:,j) = x%velocity(:,j)+matmul(skew(lin%spin),center)+matmul(turn,lin%center(:,j))
      end do
      y%position = matmul(lin%rotation,matmul(position,transpose(m%inward))) &
                  +x%pitch*lin%dposition(:,:,1)+x%azimuth*lin%dposition(:,:,2)+x%yaw*lin%dposition(:,:,3)
      y%velocity = matmul(lin%rotation,matmul(velocity,transpose(m%inward))) &
                  +x%pitch*lin%dvelocity(:,:,1)+x%azimuth*lin%dvelocity(:,:,2)+x%yaw*lin%dvelocity(:,:,3)
      y%relative = x%wind-y%velocity
      if (present(gradient)) then
         do j=1,nn
            y%relative(:,j) = y%relative(:,j)+matmul(gradient(:,:,j),y%position(:,j))
         end do
      end if
      flow = matmul(transpose(lin%frame),y%relative)+x%azimuth*lin%dflow+x%yaw*lin%yaw_flow
      y%vx = sum(lin%normal*flow,1)+lin%tilt*matmul(m%inward,slope)
      y%vy = flow(2,:)
      y%theta = x%pitch-matmul(m%inward,x%angle)
      if (all(finite([y%vx,y%vy,y%theta])).and.all(finite(y%position)).and.all(finite(y%relative))) message = ''
   end subroutine

   subroutine nodes_vjp(m,lin,y,x,message,gradient)
      type(BladeModel), intent(in) :: m
      type(NodeLinearization), intent(in) :: lin
      type(NodeOutput), intent(in) :: y
      type(NodeInput), intent(out) :: x
      character(*), intent(out) :: message
      real(wp), optional, intent(in) :: gradient(3,3,nn)
      real(wp) :: flow(3,nn), vel(3,nn), place(3,nn), slope(ns), d(3), local(11), turn(3), drive(5)
      integer :: j
      message = 'invalid node adjoint'
      if (.not.lin%valid.or..not.m%ready) return
      do j=1,nn
         flow(:,j) = y%vx(j)*lin%normal(:,j)
      end do
      flow(2,:) = y%vy
      x%wind = y%relative+matmul(lin%frame,flow)
      vel = y%velocity-x%wind
      place = y%position
      if (present(gradient)) then
         do j=1,nn
            place(:,j) = place(:,j)+matmul(x%wind(:,j),gradient(:,:,j))
         end do
      end if
      x%position = matmul(transpose(lin%rotation),matmul(place,m%inward))
      x%velocity = matmul(transpose(lin%rotation),matmul(vel,m%inward))
      do j=1,3
         d(j) = sum(place*lin%dposition(:,:,j))+sum(vel*lin%dvelocity(:,:,j))
      end do
      slope = matmul(y%vx*lin%tilt,m%inward)
      x%angle = -matmul(y%theta,m%inward)
      x%pitch = sum(y%theta)+d(1)
      turn = 0
      do j=1,ns
         local = slope(j)*lin%slope(:,j) &
                +matmul(x%position(:,j)-matmul(skew(lin%spin),x%velocity(:,j)),lin%dcenter(:,:,j))
         x%bent(:,:,j) = square(local(:9))
         x%angle(j) = x%angle(j)+local(10)
         x%pitch = x%pitch+local(11)
         turn = turn+matmul(skew(lin%center(:,j)),x%velocity(:,j))
      end do
      drive = matmul(turn,lin%dspin)
      x%omega = drive(1)
      x%pitch = x%pitch+drive(2)
      x%pitch_rate = drive(3)
      x%azimuth = d(2)+sum(flow*lin%dflow)+drive(4)
      x%rate_y = drive(5)
      x%yaw = d(3)+sum(flow*lin%yaw_flow)
      if (all(finite([x%pitch,x%azimuth,x%omega,x%pitch_rate,x%yaw,x%rate_y]))) message = ''
   end subroutine

   subroutine wrench(m,j,x,density,full,p,force,couple,rigid,message)
      type(BladeModel), intent(in) :: m
      integer, intent(in) :: j
      type(LoadInput), intent(in) :: x
      real(wp), intent(in) :: density(3)
      logical, intent(in) :: full
      type(Section), intent(inout) :: p
      real(wp), intent(out) :: force(3), couple(3), rigid
      character(*), intent(out) :: message
      real(wp) :: slope, ds(11), rot(3,3), normal(3), radial(3), center(3), dc(3,11), df(3,14), dm(3,14)
      real(wp) :: arm(3), rigid_force(3), lever(3)
      integer :: k
      if (full) then
         call geometry(x%bent(:,:,j),x%angle(j),x%pitch,p%axes,slope,p%spin,message,p%da,ds,p%dspin)
      else
         call geometry(x%bent(:,:,j),x%angle(j),x%pitch,p%axes,slope,p%spin,message)
      end if
      if (message/='') return
      rot = rotate(x%pitch)
      normal = matmul(rot,[cos(slope),0._wp,-sin(slope)])
      radial = matmul(rot,[sin(slope),0._wp,cos(slope)])
      force = density(1)*normal-density(2)*rot(:,2)
      center = matmul(p%axes,m%offset(:,j))
      couple = matmul(skew(center),force)+density(3)*radial
      p%axis = shaft(m,x%pitch)
      p%position = x%position(:,j)
      p%force = force

      ! Diagnostic AeroTqB convention: apply the same densities to the straight,
      ! untwisted-by-load blade, including its input aerodynamic center offsets.
      arm = (m%hub+m%s(j))*z+m%offset(:,j)
      rigid_force = density(1)*rot(:,1)-density(2)*rot(:,2)
      lever = matmul(skew(p%axis),arm)
      rigid = dot_product(lever,rigid_force)+p%axis(3)*density(3)
      if (.not.full) return

      do k=1,11
         dc(:,k) = matmul(square(p%da(:,k)),m%offset(:,j))
      end do
      df(:,:11) = -density(1)*outer_product(radial,ds)
      df(:,11) = df(:,11)+matmul(skew(z),force)
      df(:,12) = normal
      df(:,13) = -rot(:,2)
      df(:,14) = 0
      dm = matmul(skew(center),df)
      dm(:,:11) = dm(:,:11)-matmul(skew(force),dc)
      dm(:,:11) = dm(:,:11)+density(3)*outer_product(normal,ds)
      dm(:,11) = dm(:,11)+density(3)*matmul(skew(z),radial)
      dm(:,14) = radial
      p%wrench(:3,:) = df
      p%wrench(4:,:) = dm
      p%dtorque = dot_product(matmul(skew(z),p%axis),matmul(skew(p%position),force)+couple)
      p%rigid = 0
      p%rigid(11) = dot_product(matmul(skew(z),p%axis),matmul(skew(arm),rigid_force)) &
                   +dot_product(lever,matmul(skew(z),rigid_force))
      p%rigid(12:) = [dot_product(lever,rot(:,1)),-dot_product(lever,rot(:,2)),p%axis(3)]
   end subroutine

   ! Inertia couple per length of a section that turns with the root axes, -(J*a + w x J*w). rates holds
   ! w and a, drates their partials from root_rates. The rates of the elastic
   ! rotations are left out, because the torsion is static.
   subroutine inertia_couple(rotary,rates,drates,full,p,couple)
      real(wp), intent(in) :: rotary(3,3), rates(3,2), drates(3,2,7)
      logical, intent(in) :: full
      type(Section), intent(inout) :: p
      real(wp), intent(out) :: couple(3)
      real(wp) :: inertia(3,3), part(3,3), w(3,3)
      integer :: k
      w = skew(rates(:,1))
      inertia = matmul(matmul(p%axes,rotary),transpose(p%axes))
      couple = -matmul(inertia,rates(:,2))-matmul(w,matmul(inertia,rates(:,1)))
      if (.not.full) return
      do k=1,11
         part = matmul(matmul(square(p%da(:,k)),rotary),transpose(p%axes))
         part = part+transpose(part)
         p%gyro(:,k) = -matmul(part,rates(:,2))-matmul(w,matmul(part,rates(:,1)))
      end do
      p%gyro(:,12:) = 0
      do k=1,7
         p%gyro(:,10+k) = p%gyro(:,10+k)-matmul(inertia,drates(:,2,k)) &
            -matmul(skew(drates(:,1,k)),matmul(inertia,rates(:,1)))-matmul(w,matmul(inertia,drates(:,1,k)))
      end do
   end subroutine

   ! Modal forces that follow from the bent shape of an inextensible blade: the work of the spanwise part
   ! of air, the outboard air force, and the exact bending curvature in place of the linear one. With the
   ! tangent t, its linear change c along the span and t3 = sqrt(1-t.t), the curvature is k = c + e*t with
   ! e = (t.c)/(t3*(1+t3)). Its energy is k.E*k/2, where E is the bending stiffness D turned with the spin
   ! of the section, while the modal stiffness contains c.D*c/2. The force is the partial at fixed spin.
   subroutine bow_loads(m,q,h,air,full,modal,lin,message)
      type(BladeModel), intent(in) :: m
      real(wp), intent(in) :: q(nm), h, air(3,ns)
      logical, intent(in) :: full
      real(wp), intent(inout) :: modal(nm)
      type(LoadLinearization), intent(inout) :: lin
      character(*), intent(out) :: message
      real(wp) :: tilt(2,nm), t(2), c(2), k(2), f(2), tc, t3, e, g, dg, ddg, gain, rot(3,3), stiff(2,2), change(2,2)
      real(wp) :: a(nm), b(nm), de(nm), dk(2,nm), force(nm), bend(nm,nm), pair(nm,nm)
      integer :: j
      message = 'blade tangent outside bending domain'
      lin%hessian = 0
      lin%dmodal = 0
      do j=1,ns
         associate(d=>m%bending(:,:,j), turn=>m%turning(:,:,j), slope=>m%slope(:,:,j))
            tilt(1,:) = m%rotation(2,:,j)
            tilt(2,:) = -m%rotation(1,:,j)
            t = matmul(tilt,q)
            c = matmul(turn,q)
            if (sum(t**2)>=1) return
            t3 = sqrt(1-sum(t**2))
            tc = dot_product(t,c)
            ! g and its derivatives in t.t/2.
            g = 1/(t3*(1+t3))
            dg = (1+2*t3)*g**2/t3
            ddg = dg*(3/t3+2/(1+t3)-2/(1+2*t3))/t3
            e = g*tc
            k = c+e*t
            rot = rotate(lin%station(j)%spin)
            stiff = matmul(matmul(rot(:2,:2),d),transpose(rot(:2,:2)))
            f = matmul(stiff,k)
            a = matmul(t,tilt)
            b = matmul(c,tilt)+matmul(t,turn)
            de = g*b+tc*dg*a
            dk = turn+e*tilt+outer_product(t,de)
            force = matmul(f,dk)-matmul(matmul(d,c),turn)
            gain = m%weight(j)*(1+h*m%zone(j))
            lin%bow(:,j) = -m%weight(j)*matmul(matmul(slope,q),slope)
            modal = modal-gain*force+air(3,j)*lin%bow(:,j)
            if (.not.full) cycle
            pair = g*matmul(transpose(tilt),turn)+dg*outer_product(a,b)
            bend = matmul(transpose(dk),matmul(stiff,dk))-matmul(transpose(turn),matmul(d,turn))+dot_product(f,t) &
               *(pair+transpose(pair)+tc*(dg*matmul(transpose(tilt),tilt)+ddg*outer_product(a,a)))
            pair = outer_product(de,matmul(f,tilt))
            lin%hessian = lin%hessian+gain*(bend+pair+transpose(pair)) &
                         +m%weight(j)*air(3,j)*matmul(transpose(slope),slope)
            lin%dmodal = lin%dmodal-m%weight(j)*m%zone(j)*force
            change = matmul(quarter,stiff)
            change = change+transpose(change)
            lin%spun(:,j) = -gain*matmul(matmul(change,k),dk)
         end associate
      end do
      message = ''
   end subroutine

   ! Trapezoidal outboard integral and its transpose. The tip row is identically zero.
   function outer(s,density,reverse) result(value)
      real(wp), intent(in) :: s(ns), density(3,ns)
      logical, intent(in) :: reverse
      real(wp) :: value(3,ns), running(3), step(3)
      integer :: j
      value = 0
      if (reverse) then
         running = 0
         do j=1,ns-1
            running = running+density(:,j)
            step = (s(j+1)-s(j))/2*running
            value(:,j) = value(:,j)+step
            value(:,j+1) = value(:,j+1)+step
         end do
      else
         do j=ns-1,1,-1
            value(:,j) = value(:,j+1)+(s(j+1)-s(j))/2*(density(:,j)+density(:,j+1))
         end do
      end if
   end function

   ! BeamDyn lumps the loads at the element nodes with the shape functions N, sums the moments of these
   ! forces about each node from the tip and interpolates the nodal moments to the station. The result
   ! is sum_j arm_j x force_j plus the couples weighted with `carry`, where arm_j, the sum over i<=j of
   ! N_i(station)*(r_j-r_i), is `lever` applied to the station positions.
   pure subroutine node_levers(m,station,lever,carry)
      type(BladeModel), intent(in) :: m
      integer, intent(in) :: station
      real(wp), intent(out) :: lever(ne,ns), carry(ns)
      real(wp) :: share, passed(ns)
      integer :: j
      share = 0
      passed = 0
      carry = 0
      do j=1,ne
         share = share+m%nodal(station,j)
         passed = passed+m%nodal(station,j)*m%fit(j,:)
         lever(j,:) = share*m%fit(j,:)-passed
         carry = carry+share*m%weight*m%nodal(:,j)
      end do
   end subroutine

   ! Forces at the element nodes of a force per length given at the stations.
   pure function lumped(m,density) result(force)
      type(BladeModel), intent(in) :: m
      real(wp), intent(in) :: density(3,ns)
      real(wp) :: force(3,ne)
      integer :: j
      do j=1,ne
         force(:,j) = matmul(density,m%weight*m%nodal(:,j))
      end do
   end function

   ! Five independent torsion loads. Pivot the augmented matrix to obtain
   ! the compliance used for both K du = db - dh dK u and its transpose.
   subroutine compliance(k,inverse,message)
      real(wp), intent(in) :: k(nm,nm)
      real(wp), intent(out) :: inverse(nm,nm)
      character(*), intent(out) :: message
      real(wp) :: a(nm,2*nm), row(2*nm)
      integer :: i,j,p
      a = 0
      a(:,:nm) = k
      do i=1,nm
         a(i,nm+i) = 1
      end do
      message = 'singular torsion stiffness'
      do i=1,nm
         p = i-1+maxloc(abs(a(i:,i)),1)
         if (abs(a(p,i))<=epsilon(1._wp)*maxval(abs(k))) return
         row = a(p,:)
         a(p,:) = a(i,:)
         a(i,:) = row/row(i)
         do j=1,nm
            if (j/=i) a(j,:) = a(j,:)-a(j,i)*a(i,:)
         end do
      end do
      inverse = a(:,nm+1:)
      message = ''
   end subroutine

   ! Integrate the full curvature frame. Remove the plain integral of kappa_z
   ! and replace it with the clamped finite-element torsion displacement. The axial force of a section
   ! adds to its torsional stiffness by stretch, a ratio of stiffnesses that does not depend on h.
   subroutine torsion(m,h,beta,station,full,y,lin,message)
      type(BladeModel), intent(in) :: m
      real(wp), intent(in) :: h, beta
      integer, intent(in) :: station
      logical, intent(in) :: full
      type(LoadOutput), intent(inout) :: y
      type(LoadLinearization), intent(inout) :: lin
      character(*), intent(out) :: message
      real(wp) :: local(3,ns), curv(3,ns), basis(3,3), gain, drive(nm), u(nm), added(nm,ns)
      real(wp) :: r(3,3), step(3), a(3,3), da(3,3), plain, angle
      logical :: defined
      integer :: j,k
      do j=1,ns
         added(:,j) = m%weight(j)*m%stretch(j)*dot_product(lin%station(j)%outer,lin%station(j)%axes(:,3))*m%gradient(j,:)
      end do
      call compliance(m%stiffness+h*m%dk+matmul(added,m%gradient),lin%inverse,message)
      if (message/='') return
      do j=1,ns
         associate(p=>lin%station(j))
            local(:,j) = matmul(y%moments(:,j),p%axes)
            gain = 1+h*m%zone(j)
            basis = rotate(m%principal(j))
            do k=1,3
               p%compliance(:,k) = matmul(basis(:,k)/(m%rigidity(:,j)*gain),basis)
            end do
            curv(:,j) = matmul(p%compliance,local(:,j))
            p%dh = -m%zone(j)*curv(:,j)/gain
         end associate
      end do
      lin%my = [sin(m%principal(station)),cos(m%principal(station)),0._wp]
      y%physical = dot_product(lin%my,local(:,station))
      drive = matmul(local(3,:)*m%weight,m%gradient)
      u = matmul(lin%inverse,drive)
      lin%drift = matmul(m%dk,u)
      lin%untwist = m%weight*m%stretch*matmul(m%gradient,u)
      y%angle = matmul(m%nodal(:,2:),u)
      r = eye
      plain = 0
      do j=2,ns
         associate(p=>lin%station(j))
            step = (m%s(j)-m%s(j-1))/2*(curv(:,j)+curv(:,j-1))
            a = skew(step)
            p%turn = eye+a+matmul(a,a)/2
            if (full) then
               do k=1,3
                  da = skew(eye(:,k))
                  p%dturn(:,k) = flat(matmul(r,da+(matmul(da,a)+matmul(a,da))/2))
               end do
            end if
            r = matmul(r,p%turn)
            call section_angle(r,beta,angle,defined,p%dangle)
            if (.not.defined) then
               message = 'undefined integrated section angle'
               return
            end if
            plain = plain+step(3)
            y%angle(j) = y%angle(j)+angle-plain
         end associate
      end do
   end subroutine

   ! Physics subtracts the supplied torque once. Its blade reaction contains
   ! inertia and gravity, so use torque (deformed arm) for that residual.
   ! For angle = G(angle,x), including the node and aerodynamic maps in G,
   ! solve (I-G_angle) dangle = G_x dx, or its transpose for the angle adjoint.
   ! The integrator must include any coupled acceleration unknowns in this system.
   subroutine loads(m,x,station,y,message,lin)
      type(BladeModel), intent(in) :: m
      type(LoadInput), intent(in) :: x
      integer, intent(in) :: station
      type(LoadOutput), intent(out) :: y
      character(*), intent(out) :: message
      type(LoadLinearization), optional, target, intent(out) :: lin
      type(LoadLinearization), target :: own
      type(LoadLinearization), pointer :: work
      real(wp) :: f(3,3), df(3,3), g(3), density(3,ns), force(3), couple(3), rigid
      real(wp) :: total(3,ns), first(3,ns), outboard(3,ns), couples(3,ns), aero(3)
      real(wp) :: air(3,ns), rates(3,2), drates(3,2,7), turning(3), du(3,2), da(3,2)
      integer :: j
      message = 'invalid blade load input'
      if (.not.m%ready.or..not.all(finite([x%pitch,x%azimuth,x%h,x%angle,x%q, &
                                      x%omega,x%accel,x%pitch_rate,x%rate_y,x%acc_y]))) return
      if (.not.(all(finite(x%position)).and.all(finite(x%acceleration)).and.all(finite(x%bent)).and.all(finite(x%load)))) return
      if (station<1.or.station>ns.or.x%h<=-1) return
      work => own
      if (present(lin)) work => lin
      allocate(work%station(ns))
      call frame(m,x%azimuth,f,df)
      g = -m%gravity*matmul(rotate(x%pitch),f(3,:))
      work%dg(:,1) = matmul(skew(z),g)
      work%dg(:,2) = -m%gravity*matmul(rotate(x%pitch),df(3,:))
      call root_rates(m,x%pitch,x%omega,x%accel,x%pitch_rate,x%azimuth,x%rate_y,x%acc_y,rates,drates,work%up,work%arm_y)
      du(:,1) = matmul(skew(z),work%up)
      du(:,2) = -matmul(skew(shaft(m,x%pitch)),work%up)
      da(:,1) = matmul(skew(z),work%arm_y)
      da(:,2) = -matmul(skew(shaft(m,x%pitch)),work%arm_y)
      work%dvertical = 0
      density = matmul(x%load,transpose(m%outward))
      do j=1,ns
         associate(p=>work%station(j))
            call wrench(m,j,x,density(:,j),present(lin),p,force,couple,rigid,message)
            if (message/='') return
            y%modal = y%modal+m%weight(j)*(matmul(force,m%shape(:,:,j))+matmul(couple,m%rotation(:,:,j)))
            aero = matmul(skew(p%position),force)+couple
            y%torque = y%torque+m%weight(j)*dot_product(p%axis,aero)
            y%vertical = y%vertical+m%weight(j)*(dot_product(work%up,aero)+dot_product(work%arm_y,force))
            if (present(lin)) work%dvertical = work%dvertical+m%weight(j)*(matmul(aero,du)+matmul(force,da))
            y%rigid_torque = y%rigid_torque+m%weight(j)*rigid
            air(:,j) = force
            total(:,j) = force+m%mass(j)*(g-x%acceleration(:,j))
            p%total = total(:,j)
            ! This couple enters the section moments only. In the equations of motion the rotary inertia
            ! acts through the modal mass and the rotor inertia, and its centrifugal part is left out.
            call inertia_couple(m%rotary(:,:,j),rates,drates,present(lin),p,turning)
            couples(:,j) = couple+turning
            first(:,j) = matmul(skew(p%position),total(:,j))+couples(:,j)
         end associate
      end do
      air = outer(m%s,air,.false.)
      call bow_loads(m,x%q,x%h,air,present(lin),y%modal,work,message)
      if (message/='') return
      outboard = outer(m%s,total,.false.)
      y%moments = outer(m%s,first,.false.)
      do j=1,ns
         associate(p=>work%station(j))
            p%outer = outboard(:,j)
            y%moments(:,j) = y%moments(:,j)-matmul(skew(p%position),p%outer)
            p%moment = y%moments(:,j)
         end associate
      end do
      call torsion(m,x%h,x%pitch,station,present(lin),y,work,message)
      if (message/='') return
      call node_levers(m,station,work%lever,work%carry)
      work%arm = matmul(x%position,transpose(work%lever))
      work%push = lumped(m,total)
      work%reported = matmul(couples,work%carry)
      do j=1,ne
         work%reported = work%reported+matmul(skew(work%arm(:,j)),work%push(:,j))
      end do
      y%myl = dot_product(work%my,matmul(work%reported,work%station(station)%axes))
      work%index = station
   end subroutine

   subroutine loads_jvp(m,lin,x,y,message)
      type(BladeModel), intent(in) :: m
      type(LoadLinearization), intent(in) :: lin
      type(LoadInput), intent(in) :: x
      type(LoadOutput), intent(out) :: y
      character(*), intent(out) :: message
      real(wp) :: g(3), density(3,ns), d(14), pair(6), force(3), couple(3), aero(3), axes(3,3,ns)
      real(wp) :: total(3,ns), first(3,ns), outboard(3,ns), couples(3,ns), curv(3,ns), local(3,ns)
      real(wp) :: drive(nm), r(3,3), step(3), plain, arm(3,ne), push(3,ne), reported(3), air(3,ns), axial(ns)
      integer :: j
      message = 'invalid load tangent'
      if (.not.m%ready.or.lin%index==0) return
      y%vertical = dot_product(lin%dvertical,[x%pitch,x%azimuth])
      g = matmul(lin%dg,[x%pitch,x%azimuth])
      density = matmul(x%load,transpose(m%outward))
      do j=1,ns
         associate(p=>lin%station(j), dr=>x%position(:,j))
            d = [flat(x%bent(:,:,j)),x%angle(j),x%pitch,density(:,j)]
            axes(:,:,j) = square(matmul(p%da,d(:11)))
            pair = matmul(p%wrench,d)
            force = pair(:3)
            couple = pair(4:)
            y%modal = y%modal+m%weight(j)*(matmul(force,m%shape(:,:,j))+matmul(couple,m%rotation(:,:,j))) &
                             +lin%spun(:,j)*dot_product(p%dspin,d(:11))
            aero = matmul(skew(dr),p%force)+matmul(skew(p%position),force)+couple
            y%torque = y%torque+m%weight(j)*(dot_product(p%axis,aero)+p%dtorque*x%pitch)
            y%vertical = y%vertical+m%weight(j)*(dot_product(lin%up,aero)+dot_product(lin%arm_y,force))
            y%rigid_torque = y%rigid_torque+m%weight(j)*dot_product(p%rigid,d)
            air(:,j) = force
            total(:,j) = force+m%mass(j)*(g-x%acceleration(:,j))
            couples(:,j) = couple+matmul(p%gyro,[d(:11),x%omega,x%accel,x%pitch_rate,x%azimuth,x%rate_y,x%acc_y])
            first(:,j) = matmul(skew(dr),p%total)+matmul(skew(p%position),total(:,j))+couples(:,j)
         end associate
      end do
      air = outer(m%s,air,.false.)
      y%modal = y%modal+matmul(lin%bow,air(3,:))-matmul(lin%hessian,x%q)+x%h*lin%dmodal
      outboard = outer(m%s,total,.false.)
      y%moments = outer(m%s,first,.false.)
      do j=1,ns
         associate(p=>lin%station(j))
            y%moments(:,j) = y%moments(:,j)-matmul(skew(x%position(:,j)),p%outer)-matmul(skew(p%position),outboard(:,j))
            local(:,j) = matmul(y%moments(:,j),p%axes)+matmul(p%moment,axes(:,:,j))
            curv(:,j) = matmul(p%compliance,local(:,j))+x%h*p%dh
            axial(j) = dot_product(outboard(:,j),p%axes(:,3))+dot_product(p%outer,axes(:,3,j))
         end associate
      end do
      y%physical = dot_product(lin%my,local(:,lin%index))
      arm = matmul(x%position,transpose(lin%lever))
      push = lumped(m,total)
      reported = matmul(couples,lin%carry)
      do j=1,ne
         reported = reported+matmul(skew(arm(:,j)),lin%push(:,j))+matmul(skew(lin%arm(:,j)),push(:,j))
      end do
      y%myl = dot_product(lin%my,matmul(reported,lin%station(lin%index)%axes)+matmul(lin%reported,axes(:,:,lin%index)))
      drive = matmul(local(3,:)*m%weight-axial*lin%untwist,m%gradient)-x%h*lin%drift
      y%angle = matmul(m%nodal(:,2:),matmul(lin%inverse,drive))
      r = 0
      plain = 0
      do j=2,ns
         associate(p=>lin%station(j))
            step = (m%s(j)-m%s(j-1))/2*(curv(:,j)+curv(:,j-1))
            r = matmul(r,p%turn)+square(matmul(p%dturn,step))
            plain = plain+step(3)
            y%angle(j) = y%angle(j)+dot_product(p%dangle,[flat(r),x%pitch])-plain
         end associate
      end do
      if (all(finite([y%modal,y%angle,y%torque,y%rigid_torque,y%myl,y%physical,y%vertical])) &
          .and.all(finite(y%moments))) message = ''
   end subroutine

   subroutine loads_vjp(m,lin,y,x,message)
      type(BladeModel), intent(in) :: m
      type(LoadLinearization), intent(in) :: lin
      type(LoadOutput), intent(in) :: y
      type(LoadInput), intent(out) :: x
      character(*), intent(out) :: message
      real(wp) :: curv(3,ns), local(3,ns), drive(nm), r(3,3), step(3), plain, axes(3,3)
      real(wp) :: moment(3,ns), outboard(3,ns), first(3,ns), total(3,ns), density(3,ns)
      real(wp) :: aero(3), force(3), couple(3), g(3), d(14), reported(3), air(3,ns), axial(ns), turning(17)
      integer :: j
      message = 'invalid load adjoint'
      if (.not.m%ready.or.lin%index==0) return
      if (.not.all(finite([y%modal,y%angle,y%torque,y%rigid_torque,y%myl,y%physical,y%vertical])) &
          .or..not.all(finite(y%moments))) return
      curv = 0
      r = 0
      plain = 0
      do j=ns,2,-1
         associate(p=>lin%station(j))
            plain = plain-y%angle(j)
            r = r+y%angle(j)*square(p%dangle(:9))
            x%pitch = x%pitch+y%angle(j)*p%dangle(10)
            step = matmul(flat(r),p%dturn)+plain*z
            r = matmul(r,transpose(p%turn))
            step = (m%s(j)-m%s(j-1))/2*step
            curv(:,j) = curv(:,j)+step
            curv(:,j-1) = curv(:,j-1)+step
         end associate
      end do
      drive = matmul(matmul(y%angle,m%nodal(:,2:)),lin%inverse)
      x%h = dot_product(lin%dmodal,y%modal)-dot_product(lin%drift,drive)
      x%q = -matmul(lin%hessian,y%modal)
      axial = -lin%untwist*matmul(m%gradient,drive)
      air = 0
      air(3,:) = matmul(y%modal,lin%bow)
      air = outer(m%s,air,.true.)
      local = 0
      local(3,:) = m%weight*matmul(m%gradient,drive)
      local(:,lin%index) = local(:,lin%index)+y%physical*lin%my
      do j=1,ns
         associate(p=>lin%station(j))
            x%h = x%h+dot_product(p%dh,curv(:,j))
            local(:,j) = local(:,j)+matmul(curv(:,j),p%compliance)
            moment(:,j) = y%moments(:,j)+matmul(p%axes,local(:,j))
            outboard(:,j) = matmul(skew(p%position),moment(:,j))+axial(j)*p%axes(:,3)
            x%position(:,j) = -matmul(skew(p%outer),moment(:,j))
         end associate
      end do
      first = outer(m%s,moment,.true.)
      total = outer(m%s,outboard,.true.)
      reported = matmul(lin%station(lin%index)%axes,y%myl*lin%my)
      do j=1,ne
         x%position = x%position+outer_product(matmul(skew(lin%push(:,j)),reported),lin%lever(j,:))
         total = total+outer_product(matmul(skew(reported),lin%arm(:,j)),m%weight*m%nodal(:,j))
      end do
      g = 0
      do j=1,ns
         associate(p=>lin%station(j))
            aero = m%weight(j)*(y%torque*p%axis+y%vertical*lin%up)
            x%position(:,j) = x%position(:,j)+matmul(skew(p%total),first(:,j))+matmul(skew(p%force),aero)
            total(:,j) = total(:,j)-matmul(skew(p%position),first(:,j))
            x%acceleration(:,j) = -m%mass(j)*total(:,j)
            g = g-x%acceleration(:,j)
            force = air(:,j)+total(:,j)-matmul(skew(p%position),aero)+m%weight(j)*matmul(m%shape(:,:,j),y%modal)
            force = force+m%weight(j)*y%vertical*lin%arm_y
            couple = first(:,j)+lin%carry(j)*reported
            turning = matmul(couple,p%gyro)
            couple = couple+aero+m%weight(j)*matmul(m%rotation(:,:,j),y%modal)
            d = matmul([force,couple],p%wrench)+m%weight(j)*y%rigid_torque*p%rigid
            d(:11) = d(:11)+turning(:11)
            x%omega = x%omega+turning(12)
            x%accel = x%accel+turning(13)
            x%pitch_rate = x%pitch_rate+turning(14)
            x%azimuth = x%azimuth+turning(15)
            x%rate_y = x%rate_y+turning(16)
            x%acc_y = x%acc_y+turning(17)
            axes = outer_product(p%moment,local(:,j))
            axes(:,3) = axes(:,3)+axial(j)*p%outer
            if (j==lin%index) axes = axes+outer_product(lin%reported,y%myl*lin%my)
            d(:11) = d(:11)+matmul(flat(axes),p%da)+dot_product(lin%spun(:,j),y%modal)*p%dspin
            x%bent(:,:,j) = square(d(:9))
            x%angle(j) = d(10)
            x%pitch = x%pitch+d(11)+m%weight(j)*y%torque*p%dtorque
            density(:,j) = d(12:)
         end associate
      end do
      x%pitch = x%pitch+dot_product(lin%dg(:,1),g)+y%vertical*lin%dvertical(1)
      x%azimuth = x%azimuth+dot_product(lin%dg(:,2),g)+y%vertical*lin%dvertical(2)
      x%load = matmul(density,m%outward)
      message = ''
   end subroutine
end module FAST_Farm_WorldModel_Blade
